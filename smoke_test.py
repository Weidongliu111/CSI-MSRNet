import torch
from csi_msrnet.model import CSIMSRNet, EncoderConfig
from csi_msrnet.config import AugmentConfig
from csi_msrnet.augment import CSIAugmenter
from csi_msrnet.losses import pretraining_loss

for links in [1,3]:
    cfg=EncoderConfig(input_links=links,hidden_channels=16,ema_groups=4)
    model=CSIMSRNet(cfg,num_classes=7 if links==1 else 6,projection_hidden=32,projection_dim=16)
    x=torch.randn(4,links,30,40)
    aug=CSIAugmenter(AugmentConfig())
    x1=torch.stack([aug(t) for t in x]); x2=torch.stack([aug(t) for t in x])
    h1,z1=model.forward_ssl(x1); h2,z2=model.forward_ssl(x2)
    loss,parts=pretraining_loss(h1,z1,h2,z2,.2,.1)
    logits=model(x)
    assert logits.shape==(4,7 if links==1 else 6)
    assert torch.isfinite(loss)
    print('OK',links,logits.shape,float(loss),parts)
