import torch
from torch import nn
from .fusion import CrossModalTransformerFusion
from .memory_mixers import build_memory
from .candidate_mixers import VectorCandidateMixer,BidirectionalMambaMixer,masked_mean

class UniversalFusion(CrossModalTransformerFusion):
    def __init__(self,hidden_dim,num_dataset_classes,core="transformer",missing="mask",memory_core="shared_transformer",**kwargs):
        if core not in ("transformer","mlp","kan","mamba"):raise ValueError(core)
        if missing not in ("mask","null"):raise ValueError(missing)
        if memory_core not in ("shared_transformer","same_as_candidate"):raise ValueError(memory_core)

        super().__init__(hidden_dim,num_dataset_classes,fusion_architecture="transformer",**kwargs)
        self.candidate_core=core;self.missing_mode=missing;self.memory_core=memory_core
        if core!="transformer":
            del self.yolo_gd_cross_attn,self.cross_attn_norm,self.encoder
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(20260913+torch.initial_seed()-42)
                self.candidate_mixer=(BidirectionalMambaMixer(hidden_dim,layers=kwargs.get("num_layers",2))
                                      if core=="mamba" else VectorCandidateMixer(core,hidden_dim,bottleneck=288 if core=="kan" else 728))
        if memory_core=="same_as_candidate" and core!="transformer":
            del self.memory_encoder
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(20260914+torch.initial_seed()-42)
                self.memory_encoder=build_memory(core,hidden_dim,kwargs.get("dropout",.1))
    def _mix_candidate_tokens(self,prior,roi,reliability,semantic,query,geometry,valid,source,batch_indices):
        mask=torch.ones((len(prior),6),dtype=torch.bool,device=prior.device)
        if self.missing_mode=="mask":mask[:,2:5]=valid[:,None]
        if self.candidate_core=="transformer":
            q=torch.stack((prior,roi,reliability),1)
            kv=torch.stack((semantic,query,geometry),1)
            if self.missing_mode=="null":
                update=self.yolo_gd_cross_attn(q,kv,kv,need_weights=False)[0]
                q=self.cross_attn_norm(q+update)
            else:
                rows=valid.nonzero(as_tuple=False).flatten()
                if len(rows):
                    update=self.yolo_gd_cross_attn(q[rows],kv[rows],kv[rows],need_weights=False)[0]
                    q=q.clone()
                    q[rows]=self.cross_attn_norm(q[rows]+update)
            seq=torch.stack((q[:,0],q[:,1],semantic,query,geometry,q[:,2]),1)
        else:
            seq=torch.stack((prior,roi,semantic,query,geometry,reliability),1)
        seq=seq+self.type_embedding[None,:,:]+source[:,None,:]

        seq=torch.where(mask[:,:,None],seq,torch.zeros_like(seq))
        if self.candidate_core=="transformer":
            encoded=self.encoder(seq,src_key_padding_mask=~mask)
            fused=masked_mean(encoded,mask)
        else:
            fused=self.candidate_mixer(seq,mask)
        return self._apply_detection_memory(fused,batch_indices)
