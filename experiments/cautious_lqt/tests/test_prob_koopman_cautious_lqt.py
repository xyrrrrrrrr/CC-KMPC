import numpy as np
import pytest
import torch
from torch.autograd.functional import jacobian
from model import ProbKoopmanStage1, JacobianBlockCovHead
from controller import CautiousLQTController, cautious_terms

MODES=('bilinear','control-lifted')
def sample(mode,act='silu'):
    torch.manual_seed(45)
    p=ProbKoopmanStage1(3,2,mode,latent=5,activation=act,use_bias=True).double()
    with torch.no_grad():
        p.blocks.normal_(0,.1)
        p.B.normal_(0,.2)
        p.transition.bias.fill_(.005)
    z=torch.randn(4,8,dtype=torch.double)
    u=torch.randn(4,2,dtype=torch.double)
    return p,z,u

def check(tag,error,tol):
    value=float(torch.as_tensor(error).abs().max())
    print(tag,format(value,'.12g'))
    assert value<tol

@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('activation',('silu','elu','tanh'))
def test_jac(mode,activation):
    p,z,u=sample(mode,activation)
    x=z[:,:3]
    a=torch.stack([jacobian(lambda v:p.encode(v)[0],s) for s in x])
    b=torch.stack([jacobian(lambda v:p.gain(v).log(),s).T for s in x])
    c=torch.stack([jacobian(lambda v:p(v,t),s) for s,t in zip(z,u)])
    for actual,target in [(p.encoder_mean_jacobian(x),a),(p.control_log_gain_jacobian(x),b),
                          (p.predictor_state_jacobian(z,u),c)]:
        check('jac',actual-target,1e-5)

@pytest.mark.parametrize('mode',MODES)
def test_damp(mode):
    p,z,u=sample(mode)
    lv=p.encode(z[:,:3])[1]
    with torch.no_grad():
        draws=z.expand(20000,-1,-1).clone()
        draws[:,:,3:]+=torch.randn_like(draws[:,:,3:])*(.5*lv).exp()
        est=(p(draws,u)-p(z,u)).square().sum(-1).mean()
        exact=p.damping(z,u,lv)
        check('damp',(est-exact)/exact,.02)

@pytest.mark.parametrize('kind',('diag','lowrank_diag'))
def test_nll(kind):
    p,z,u=sample('bilinear')
    head=JacobianBlockCovHead(p,kind).double()
    parts=head.components(p,z,u)
    chol=torch.linalg.cholesky(head.assemble(*parts))
    e=z*.01
    brute=.5*torch.linalg.solve_triangular(chol,e.unsqueeze(-1),upper=False).square().sum((-1,-2))+chol.diagonal(dim1=-2,dim2=-1).log().sum(-1)
    check('nll',head.scores(e,*parts)[0]-brute,1e-5)

def test_freeze():
    p,z,u=sample('control-lifted')
    p.eval().requires_grad_(False)
    saved=[v.clone() for v in p.parameters()]
    head=JacobianBlockCovHead(p).double()
    opt=torch.optim.Adam(head.parameters())
    before=head.net[-1].weight.clone()
    for _ in range(3):
        opt.zero_grad()
        head.scores(z,*head.components(p,z,u))[0].mean().backward()
        opt.step()
    diff=max(float((v-old).abs().max()) for v,old in zip(p.parameters(),saved))
    print('freeze',diff)
    assert diff==0 and all(v.grad is None for v in p.parameters()) and not torch.equal(before,head.net[-1].weight)

def test_hadamard():
    p,z,u=sample('control-lifted')
    B=p.B.detach().numpy()
    V=p.control_log_gain_jacobian(z[:,:3])[0].detach().numpy()
    A=p.transition.weight.detach().numpy()
    P=(z.T@z).numpy()
    L=P+np.eye(8)
    blocks=np.stack([np.outer(b,v) for b,v in zip(B.T,np.pad(V,((0,5),(0,0))).T)])
    dr,q=cautious_terms(A,B,V,None,L,P,3)
    check('hadamard',dr-np.array([[np.trace(b.T@L@c@P) for c in blocks] for b in blocks]),1e-5)
    check('hadamard',q-np.array([np.trace(L@A@P@b.T) for b in blocks]),1e-5)

def controller(mode,cautious=True,kappa=0.):
    p,z,_=sample(mode)
    head=JacobianBlockCovHead(p).double()
    c=CautiousLQTController(p,head,np.eye(3),np.eye(2),np.eye(3),-np.ones(3),np.ones(3),
                           enable_cautious_cov=cautious,kappa_safe=kappa)
    return c

@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('closed',(True,False))
def test_psd(mode,closed):
    c=controller(mode)
    c.closed=closed
    x=np.ones(3)*.1
    for _ in range(2):
        c.compute_control(x,np.zeros((9,3)),True)
    matrices=list(c.diag['cov'])+[v for stage in c.diag['matrices'] for v in stage]
    symmetry=max(np.max(abs(v-v.T)) for v in matrices)
    mineig=min(np.linalg.eigvalsh(v).min() for v in matrices)
    minS=min(np.linalg.eigvalsh(stage[-1]).min() for stage in c.diag['matrices'])
    print('psd',symmetry,mineig,minS)
    assert symmetry<=1e-8 and mineig>=-1e-8 and minS>0

@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('cautious,kappa',[(True,0.),(False,1.5)])
def test_horizon(mode,cautious,kappa):
    c=controller(mode,cautious,kappa)
    refs=np.full((9,3),.995)
    x=np.full(3,.8)
    before=c.compute_control(x,refs)
    c.reset()
    original=c.head.assemble
    def perturb(*args):
        matrix=original(*args)
        matrix[-2]+=torch.eye(c.h)*.01
        return matrix
    c.head.assemble=perturb
    after=c.compute_control(x,refs)
    change=np.max(abs(after-before))
    print('horizon',change)
    assert change>1e-10

