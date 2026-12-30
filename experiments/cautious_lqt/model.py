"""Sensitivity-damped operator and triangular Gaussian innovation model."""
import torch
from torch import nn
from torch.nn import functional as F

ACT = {'silu': nn.SiLU, 'elu': nn.ELU, 'tanh': nn.Tanh}


def mlp(n, out, activation):
    return nn.Sequential(nn.Linear(n, 64), ACT[activation](), nn.Linear(64, 64),
                         ACT[activation](), nn.Linear(64, out))


def differential(net, x):
    """Return batched outputs and their forward-mode input derivative."""
    jac = torch.eye(x.shape[-1], dtype=x.dtype, device=x.device)
    for layer in net:
        if isinstance(layer, nn.Linear):
            jac = layer.weight @ jac
        else:
            if isinstance(layer, nn.SiLU):
                s = x.sigmoid()
                slope = s * (1 + x * (1-s))
            elif isinstance(layer, nn.ELU):
                slope = x.clamp_max(0).exp()
            else:
                slope = 1-x.tanh().square()
            jac = slope.unsqueeze(-1)*jac
        x = layer(x)
    return x, jac


class ProbKoopmanStage1(nn.Module):
    def __init__(self, n, m, mode, latent=20, activation='silu', use_bias=False):
        super().__init__()
        if mode not in ('bilinear','control-lifted'):
            raise ValueError(mode)
        self.n, self.m, self.h, self.mode = n, m, n+latent, mode
        self.encoder = mlp(n, 2*latent, activation)
        self.decoder = mlp(latent, n, activation)
        self.gate = mlp(n, m, activation)
        self.transition = nn.Linear(self.h, self.h, bias=use_bias)
        self.B = nn.Parameter(torch.randn(self.h,m)*.02)
        self.blocks = nn.Parameter(torch.zeros(m,self.h,self.h))
        with torch.no_grad():
            self.transition.weight.copy_(.99*torch.eye(self.h))
            if use_bias:
                self.transition.bias.zero_()

    def encode(self,x):
        mu, lv = self.encoder(x).chunk(2,-1)
        return mu, lv.clamp(-10,2)

    def lift(self,x):
        return torch.cat((x,self.encode(x)[0]),-1)

    def gain(self,x):
        return .1+.9*self.gate(x).sigmoid()

    def encoder_mean_jacobian(self,x):
        return differential(self.encoder,x)[1][...,:self.h-self.n,:]

    def gain_derivatives(self,x):
        raw, jac = differential(self.gate,x)
        s = raw.sigmoid()
        g = .1+.9*s
        return g, ((.9*s*(1-s)/g).unsqueeze(-1)*jac).transpose(-1,-2)

    def control_log_gain_jacobian(self,x):
        return self.gain_derivatives(x)[1]

    def coupling(self,z):
        if self.mode == 'control-lifted':
            return self.B.expand(*z.shape[:-1],self.h,self.m)
        return self.B + torch.einsum('mij,...j->...im',self.blocks,z)

    def forward(self,z,u):
        action = u*self.gain(z[...,:self.n]) if self.mode=='control-lifted' else u
        return self.transition(z)+(self.coupling(z)@action.unsqueeze(-1)).squeeze(-1)

    def predictor_state_jacobian(self,z,u,gate_data=None):
        A = self.transition.weight
        if self.mode == 'bilinear':
            return A+torch.einsum('...m,mij->...ij',u,self.blocks)
        g,V = self.gain_derivatives(z[...,:self.n]) if gate_data is None else gate_data
        return A+F.pad((self.B*(u*g).unsqueeze(-2))@V.transpose(-1,-2),(0,self.h-self.n))

    def damping(self,z,u,lv):
        block = self.transition.weight[:,self.n:]
        if self.mode=='bilinear':
            block = block+torch.einsum('...m,mij->...ij',u,self.blocks[:,:,self.n:])
        return (lv.exp()*block.square().sum(-2)).sum(-1).mean()

    def objective(self,x,u,y,lambda_kl=1e-4,lambda_damp=1.,lambda_dyn=1.,deterministic=False):
        mu,lv=self.encode(x)
        z=torch.cat((x,mu),-1)
        sample=mu if deterministic else mu+torch.randn_like(mu)*(.5*lv).exp()
        rec=(self.decoder(sample)-x).square().sum(-1).mean()
        dynamics=(self(z,u)-self.lift(y)).square().sum(-1).mean()
        if deterministic:
            return rec+lambda_dyn*dynamics
        kl=.5*(mu.square()+lv.exp()-lv-1).sum(-1).mean()
        return rec+lambda_kl*kl+lambda_dyn*(dynamics+lambda_damp*self.damping(z,u,lv))


class JacobianBlockCovHead(nn.Module):
    def __init__(self,model,phys_cov_type='lowrank_diag',rank_x=None,epsilon_x=1e-6,epsilon_phi=1e-6):
        super().__init__()
        if phys_cov_type not in ('lowrank_diag','diag'):
            raise ValueError(phys_cov_type)
        self.n,self.h=model.n,model.h
        self.rank=(rank_x if rank_x is not None else (1 if self.n==2 else 2)) if phys_cov_type=='lowrank_diag' else 0
        self.eps_x,self.eps_phi=epsilon_x,epsilon_phi
        self.net=nn.Sequential(nn.Linear(model.h+model.m,64),nn.SiLU(),nn.Linear(64,self.h+self.n*self.rank))
        with torch.no_grad():
            self.net[-1].weight.mul_(.01)
            self.net[-1].bias.zero_()
            self.net[-1].bias[:self.h].fill_(-8.)

    def components(self,model,z,u,pred=None,delta_sigma_v=None,*,jacobian=None):
        raw=self.net(torch.cat((z,u),-1))
        dx,dp,fac=raw.split([self.n,self.h-self.n,self.n*self.rank],-1)
        sx=torch.diag_embed(F.softplus(dx)+self.eps_x)
        if self.rank:
            U=fac.reshape(*fac.shape[:-1],self.n,self.rank)
            sx=sx+U@U.transpose(-1,-2)
        if delta_sigma_v is not None:
            shift=torch.as_tensor(delta_sigma_v,dtype=z.dtype,device=z.device)
            if shift.shape!=(self.n,self.n) or not torch.allclose(shift,shift.T):
                raise ValueError('Expected symmetric physical covariance shift')
            sx=sx+shift
            torch.linalg.cholesky(sx)
        if jacobian is None:
            pred=model(z,u) if pred is None else pred
            jacobian=model.encoder_mean_jacobian(pred[...,:self.n])
        return sx,F.softplus(dp)+self.eps_phi,jacobian

    @staticmethod
    def assemble(sx,d,J):
        cross=J@sx
        return torch.cat((torch.cat((sx,cross.transpose(-1,-2)),-1),
                          torch.cat((cross,cross@J.transpose(-1,-2)+torch.diag_embed(d)),-1)),-2)

    def scores(self,error,sx,d,J):
        ex=error[...,:self.n,None]
        eta=error[...,self.n:]-(J@ex).squeeze(-1)
        chol=torch.linalg.cholesky(sx)
        physical=torch.linalg.solve_triangular(chol,ex,upper=False).square().sum((-1,-2))
        full=physical+(eta.square()/d).sum(-1)
        nll=.5*(full+2*chol.diagonal(dim1=-2,dim2=-1).log().sum(-1)+d.log().sum(-1))
        first=(J@sx*J).sum((-1,-2))
        return nll,physical/self.n,full/self.h,first/(first+d.sum(-1))

