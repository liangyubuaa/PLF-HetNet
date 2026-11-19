from dataclasses import dataclass
import torch
from torchvision.ops import box_iou

@dataclass
class Detections:
    boxes: torch.Tensor
    scores: torch.Tensor
    labels: torch.Tensor
    probabilities: torch.Tensor
    batch_indices: torch.Tensor

    def validate(self, batch_size):
        n=len(self.boxes)
        if self.boxes.shape!=(n,4) or self.scores.shape!=(n,) or self.labels.shape!=(n,):
            raise ValueError("Invalid detection shapes")
        if self.batch_indices.shape!=(n,) or self.probabilities.ndim!=2 or self.probabilities.shape[0]!=n:
            raise ValueError("Invalid category or batch shape")
        num_classes=self.probabilities.shape[1]
        if num_classes<=0:
            raise ValueError("Detections must contain at least one class")
        if self.labels.dtype!=torch.long or self.batch_indices.dtype!=torch.long:
            raise ValueError("Indices must be long")
        for value in (self.boxes,self.scores,self.probabilities):
            if not torch.isfinite(value).all(): raise ValueError("Nonfinite canonical detections")
        if n and ((self.boxes<0).any() or (self.boxes>1).any()
                  or (self.labels<0).any() or (self.labels>=num_classes).any()
                  or (self.batch_indices<0).any() or (self.batch_indices>=batch_size).any()):
            raise ValueError("Invalid normalized coordinates, labels, or batch indices")

@dataclass(frozen=True)
class UnionConfig:
    append_policy: str="all_qualified"
    association: str="same_class_iou"
    append_threshold: float=.35
    match_threshold: float=.3
    min_iou: float=0.
    iou_weight: float=.5
    class_weight: float=.3
    score_weight: float=.2

def match_detections(yolo, large, yi, li, config):
    n=len(yi); device=yolo.boxes.device
    indices=torch.full((n,),-1,dtype=torch.long,device=device)
    strength=yolo.scores.new_zeros(n)
    valid=torch.zeros(n,dtype=torch.bool,device=device)
    if config.association=="none" or n==0 or len(li)==0:
        return indices,strength,valid
    iou=box_iou(yolo.boxes[yi],large.boxes[li])
    if config.association=="same_class_iou":
        score=iou.masked_fill(yolo.labels[yi,None]!=large.labels[None,li],-1.)
    elif config.association=="weighted":
        similarity=yolo.probabilities[yi] @ large.probabilities[li].T
        score=config.iou_weight*iou+config.class_weight*similarity+config.score_weight*large.scores[li][None,:]
    else: raise ValueError("Unknown matching strategy")
    if config.min_iou>0: score=score.masked_fill(iou<config.min_iou,-1.)
    best,local=score.max(1)
    valid=best>=config.match_threshold
    indices[valid]=li[local[valid]]
    strength=best.clamp_min(0)
    return indices,strength,valid

def build_union(yolo,large,batch_size,config):
    if batch_size<=0: raise ValueError("Batch size must be positive")
    if config.append_policy not in ("all_qualified","unmatched_qualified"):
        raise ValueError("Unknown append policy")
    yolo.validate(batch_size);large.validate(batch_size)
    if yolo.probabilities.shape[1]!=large.probabilities.shape[1]:
        raise ValueError("YOLO and large-model class spaces differ")
    if len(yolo.boxes) and not (yolo.boxes[:,2:]>yolo.boxes[:,:2]).all():
        raise ValueError("Native YOLO input must already contain valid boxes")
    large_valid=(large.boxes[:,2:]>large.boxes[:,:2]).all(1)
    parts=[]
    for batch_id in range(batch_size):
        yi=(yolo.batch_indices==batch_id).nonzero(as_tuple=False).flatten()
        li=((large.batch_indices==batch_id)&large_valid).nonzero(as_tuple=False).flatten()
        matched,strength,valid=match_detections(yolo,large,yi,li,config)
        add=li[large.scores[li]>=config.append_threshold]
        if config.append_policy=="unmatched_qualified" and len(add) and valid.any():
            used=matched[valid]
            add=add[~(add[:,None]==used[None,:]).any(1)]
        ns,ng=len(yi),len(add);device=yolo.boxes.device
        source=torch.cat((torch.zeros(ns,dtype=torch.long,device=device),torch.ones(ng,dtype=torch.long,device=device)))

        large_feature_valid=torch.cat((valid,torch.ones(ng,dtype=torch.bool,device=device)))
        cross_match_valid=torch.cat((valid,torch.zeros(ng,dtype=torch.bool,device=device)))
        parts.append(dict(
            proposal_boxes=torch.cat((yolo.boxes[yi],large.boxes[add])),
            proposal_scores=torch.cat((yolo.scores[yi],large.scores[add])),
            proposal_class_ids=torch.cat((yolo.labels[yi],large.labels[add])),
            proposal_class_probs=torch.cat((yolo.probabilities[yi],large.probabilities[add])),
            proposal_batch_indices=torch.full((ns+ng,),batch_id,dtype=torch.long,device=device),
            proposal_source=source,
            large_indices=torch.cat((matched,add)),
            large_feature_valid=large_feature_valid,
            cross_match_valid=cross_match_valid,
            association_scores=torch.cat((strength,strength.new_zeros(ng))),
            match_scores=torch.cat((strength,large.scores[add])),
            yolo_detection_valid=source.eq(0),
            yolo_roi_valid=torch.ones(ns+ng,dtype=torch.bool,device=device),
        ))
    out={k:torch.cat([p[k] for p in parts],0) for k in parts[0]}
    out["num_yolo_proposals"]=torch.tensor(len(yolo.boxes),device=yolo.boxes.device)
    return out
