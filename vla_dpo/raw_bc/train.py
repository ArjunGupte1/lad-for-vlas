"""Native seven-coordinate flow loss, extracted unchanged from the BC trainer.
Source: origin/arjun/vla-dpo at 175c8cc; retained to reproduce the distilled policy.
"""
import torch
EMA = "fdb834925d6c35f0bf31c58096fe754f34ce1391833827c2925ab9e324402fd3"
STATS = "8086bcae3c77d41dc05ebe1759912c3eb3e9855d158670d92e79de55f518e579"

def forward(policy,batch,noise,flow_time):
    p=policy.policy
    images,masks=p._preprocess_images(batch)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        losses=policy.pi05_model(images,masks,batch["observation.language.tokens"],batch["observation.language.attention_mask"],
                               p.prepare_action(batch),noise=noise,time=flow_time)
    return losses[...,:7].float()
