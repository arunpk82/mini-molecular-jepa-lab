import unittest
import numpy as np
from experiment import init, forward, backward, split, pretrain, data, DATA_SHA, D, Z, sha
class TestExperiment(unittest.TestCase):
    def test_dataset(self):
        self.assertEqual(sha("data/delaney-processed.csv"), DATA_SHA)
        smiles,sc,y,x,desc,n,dup=data("data/delaney-processed.csv")
        self.assertEqual(n,1128)
        self.assertEqual(len(smiles),len(set(smiles)))
        self.assertEqual(sum(dup),n)
        a,b,c=split(sc)
        self.assertEqual(len(a)+len(b)+len(c),len(y))
        self.assertFalse(set(sc[i] for i in a)&set(sc[i] for i in b))
        self.assertFalse(set(sc[i] for i in a)&set(sc[i] for i in c))
        self.assertFalse(set(sc[i] for i in b)&set(sc[i] for i in c))
        self.assertTrue(np.isfinite(x).all() and np.isfinite(y).all())
    def test_backprop(self):
        rng=np.random.default_rng(0);x=rng.normal(size=(5,D)).astype(np.float32);p=init(7);h,z=forward(x,p);g=rng.normal(size=z.shape).astype(np.float32)
        grads=backward(x,h,g,p)
        for i,idx in [(0,(3,5)),(1,(5,)),(2,(7,2)),(3,(4,))]:
            orig=p[i][idx];eps=.001
            p[i][idx]=orig+eps; plus=np.sum(forward(x,p)[1]*g)
            p[i][idx]=orig-eps; minus=np.sum(forward(x,p)[1]*g)
            p[i][idx]=orig
            self.assertAlmostEqual(float((plus-minus)/(2*eps)),float(grads[i][idx]),delta=.003)
    def test_pretrain_smoke(self):
        rng=np.random.default_rng(0);x=rng.binomial(1,.03,size=(30,D)).astype(np.float32)
        p,h=pretrain(x,seed=13,epochs=2)
        self.assertEqual(forward(x,p)[1].shape,(30,Z))
        self.assertTrue(np.isfinite(forward(x,p)[1]).all())
        self.assertTrue(np.isfinite(h[-1]["latent_mse"]))
if __name__=="__main__": unittest.main()
