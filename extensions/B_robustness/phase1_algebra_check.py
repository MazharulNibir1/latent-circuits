# Phase 1 algebra check only: no training. CPU.
import sys,torch,math
sys.path.insert(0,'./src')
from unify import exp_latent,rnn,task
torch.set_num_threads(4)
dev=torch.device('cpu');g=torch.Generator().manual_seed(0)
C=exp_latent.planted_circuit(dev)
u,_,_=task.make_trials(1,1,g,dev)
x=rnn.simulate(C['W_rec'],C['W_in'],u,.2,0,g)
c=torch.exp(.5*torch.randn(8,generator=g))
x2=rnn.simulate(C['W_rec']*c[:,None]/c[None],C['W_in']*c[:,None],u,.2,0,g)
print('diag rescaling identity, max err',(x2-x*c).abs().max().item())
X=x.reshape(-1,8).double();S=X.T@X
var=((X-X.mean(0))**2).sum()
print('N M |offdiag corr| mean, frac var lost: best orthonormal Q with correct w (free diag scale) / with one global scale; colnorm cv')
for N in (50,200,2000):
  for M in (N,100,50,25,12):
    if M>N or (M==N and N==2000): continue
    R=[]
    for s in range(40):
      Q=torch.linalg.qr(torch.randn(N,8,generator=g,dtype=torch.double))[0]
      q=Q[torch.randperm(N,generator=g)[:M]]
      G=q.T@q;d=G.diag().sqrt();K=(G/d[:,None]/d[None]);off=(K-torch.eye(8)).abs().sum()/56
      Y=q; yy=(q@S@q.T).trace(); vy=(lambda Z:((Z-Z.mean(0))**2).sum())(X@q.T)
      def best(diag):
        D=torch.full((8,),math.sqrt(M/N),dtype=torch.double)
        for _ in range(300):
          U,_,V=torch.linalg.svd(q@S@torch.diag(D),full_matrices=False);P=U@V
          num=(P.T@q@S).diag()
          D=num/S.diag() if diag else torch.full((8,),(num.sum()/S.trace()).item(),dtype=torch.double)
        return ((yy-2*(D*num).sum()+(D**2*S.diag()).sum())/vy).item()
      R.append((off.item(),best(True),best(False),(d.std()/d.mean()).item()))
    print(N,M,*['%.4f'%v for v in torch.tensor(R).mean(0).tolist()])
