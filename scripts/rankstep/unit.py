"""Matrix calculus, perfect transfer, zero tasks and functional coordinate checks."""
import torch
from models.rankstep.metric import calibrate,moment,rotate,power,factors,MODES

def verify():
    torch.manual_seed(8400)
    torch.set_default_dtype(torch.float64)
    try:
        n=64
        cases=[]
        for j in range(5):
            pairs=[]
            for t in range(3):
                d=torch.randn(n,4,9);p=torch.randn(n,4,10)
                d[t].zero_();p[t].zero_()
                if t:
                    d[3]=pairs[0][0][3]
                    p[3]=pairs[0][1][3]
                pairs.append((d,p))
            cases.append(pairs)
        joint=sum(moment(c)for c in cases)
        concat=[tuple(torch.cat(q,-1)for q in zip(*(u[i]for u in cases)))for i in range(3)]
        torch.testing.assert_close(joint,moment(concat))
        D=torch.randn(n,4,9)
        P=torch.randn(n,4,10)
        err=0.;gap=0.;inv=0.
        inner=lambda g,j:sum((a*b).sum((1,2))for a,b in zip(g,j))
        g=concat[0]
        for m in MODES:
            H=calibrate(joint,m)
            op=factors(H)
            eig=torch.linalg.eigvalsh(H)
            assert (abs(eig)<=1+1e-10).all()
            assert H[0].abs().max()==0 and H[3].abs().max()<1.e-12
            eye=torch.eye(4)
            inv=max(inv,float(abs(op[0]@op[1]-eye).max()))
            h,Dp=factors(.5*H)
            alt=(h@P).transpose(-1,-2)@(Dp@D)
            gap=max(gap,float(abs(alt-P.transpose(-1,-2)@D).max()))
            q=rotate(g,op)
            torch.testing.assert_close(power(g),power(q),atol=1.e-10,rtol=1.e-9)
            if m=="off":
                for a,b in zip(q,g):torch.testing.assert_close(a,b)
                continue
            u=concat[1] if m=="cross"else concat[2]if m=="along"else tuple((a+b)/2 for a,b in zip(concat[1],concat[2]))
            for _ in range(4):
                z=torch.randn(n,4,4)
                z=.5*(z+z.transpose(-1,-2))
                def value(z):
                    r=factors(z)
                    y=tuple(a@b for a,b in zip(r,g))
                    return inner(y,u)/(power(y)*power(u)).sqrt().clamp_min(1.e-70)
                h=1.e-5
                derivative=(value(h*z)-value(-h*z))/(2*h)
                err=max(err,float(abs(derivative-(z*H).sum((-1,-2))).max()))
        assert inv<1.e-11 and gap<1.e-10 and err<1.e-7,(inv,gap,err)
        return dict(differential=err,coordinate=gap,inverse=inv)
    finally:
        torch.set_default_dtype(torch.float32)
