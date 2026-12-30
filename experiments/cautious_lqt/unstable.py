"""Apply the repository trajectory collector to the separate unstable Gym plant."""
import numpy as np
from train import OUT,fit
from rkvae import System,collect
from gym_env.pendulum import PendulumEnv

class Unstable(System):
    def __init__(self):
        super().__init__('damping')
        self.env=PendulumEnv()
    def state(self):
        return self.env.state.copy()
    def step(self,u,sigma,rng):
        self.env.step(float(np.clip(u[0],-8,8)))
        noise=sigma*rng.standard_normal(2)*self.scale
        return self.set(self.state()+noise),noise

if __name__=='__main__':
    env=Unstable()
    for tag,count,seed in [('train',128,2),('val',48,10002)]:
        np.save(OUT/f'unstable_{tag}.npy',collect(env,count,24,.002,seed))
    fit(('unstable','bilinear','damped'))

