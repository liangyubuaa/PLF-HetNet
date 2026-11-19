from __future__ import annotations
import json,hashlib,importlib
from pathlib import Path
import torch
from torch import nn
from torchvision.ops import roi_align,box_iou,batched_nms
from . import adapters
from .category import SemanticCOCOCategory
from .roi_extractor import YOLOFeatureRoIExtractor
from .weights import load_yolo_checkpoint,infer_yolo_feature_channels
from .fusion import YOLODetectionPriorEncoder
from .universal_fusion import UniversalFusion
from .universal_union import Detections,UnionConfig,build_union

ROOT=Path(__file__).resolve().parent
ROUTE=json.loads((ROOT/'route.json').read_text())
TEACHER_BOX_CONVENTION='continuous_normalized_xyxy_original'

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def recipe():
    return dict(image_size=640,native_rect=True,padding=.5,batch_size=8,precision='float32',
                conf_threshold=.001,multi_label=True,nms_iou=ROUTE['native_nms_iou'],max_det=300,
                gd_min_score=.35,match_min_iou=.3,gd_upper_corner_add_one=False,
                category='original_semantic_token_plus_coco_prior_residual_mapping',category_prior_probability=.95,yolo_class_prior='assigned_native_candidate',roi_output_size=7,
                roi_sampling_ratio=-1,roi_aligned=True,hidden_dim=256,transformer_heads=8,
                transformer_layers=1,memory_tokens=2,postprocess_iou=.7,postprocess_score=.001,
                calibrator_required=bool(ROUTE['calibrator_required']),
                calibrator_features='original_9_features_on_original_normalized_native_boxes',
                calibrator_alpha=1.,calibrator_beta=.1,calibrator_floor=.05)



class NativeRoIExtractor(YOLOFeatureRoIExtractor):
    def __init__(self,channels,width=256):
        super().__init__(channels,width,roi_size=7,num_levels=len(channels),normalized_boxes=False)
        self.channels=list(channels)
    def forward(self,maps,boxes,batch_indices,metadata,image_size,ablation='none'):
        rois=boxes.new_empty((len(boxes),5));rois[:,0]=batch_indices.to(boxes.dtype)
        for i,meta in enumerate(metadata):
            mask=batch_indices==i
            scale=boxes.new_tensor([meta['width'],meta['height']]*2)
            gain=float(meta['ratio_pad'][0][0]);px,py=meta['ratio_pad'][1]
            rois[mask,1:]=boxes[mask]*scale*gain+boxes.new_tensor([px,py,px,py])
        for fmap in maps:
            if abs(fmap.size(-2)/image_size[0]-fmap.size(-1)/image_size[1])>1e-9:
                raise ValueError('Nonuniform feature stride')
        selected=[torch.zeros_like(m) for m in maps] if ablation=='zero_yolo_roi' else maps
        visual,tokens=super().forward(selected,rois[:,1:],batch_indices,image_size)
        return tokens,visual,rois


def same_class_match(boxes,labels,other_boxes,other_labels,threshold=.3):
    idx=torch.zeros(len(boxes),dtype=torch.long,device=boxes.device)
    iou=boxes.new_zeros(len(boxes));valid=torch.zeros(len(boxes),dtype=torch.bool,device=boxes.device)
    if len(boxes) and len(other_boxes):
        overlaps=box_iou(boxes,other_boxes).masked_fill(labels[:,None]!=other_labels[None,:],-1.)
        iou,idx=overlaps.max(1);valid=iou>=threshold;iou=iou.clamp_min(0)
    return idx,iou,valid

class TransformerExperiment(nn.Module):
    def __init__(
        self,device='cuda',init_policy='conservative',core='transformer',
        append_policy='all_qualified',association='same_class_iou',duplicate_iou=.7,missing='mask',
        confidence_target='geometric',memory_core='shared_transformer',
        prediction_mode='full',confidence_mode='prior_residual',
        max_conf_logit_delta=1.0,max_box_delta=0.10,box_refinement='cascade',
        detector_weights=None,detector_sha256=None,
    ):
        super().__init__();self.device=torch.device(device);self.recipe=recipe();self.init_policy=init_policy
        weights_path=Path(detector_weights or ROUTE['yolo_weights']).resolve()
        actual_hash=sha256(weights_path)
        expected_hash=detector_sha256
        if expected_hash is None and detector_weights is None:
            expected_hash=ROUTE.get('yolo_weights_sha256')
        if expected_hash is not None and actual_hash!=expected_hash:
            raise ValueError('Wrong YOLO checkpoint: '+str(weights_path))
        self.detector_identity={'path':str(weights_path),'sha256':actual_hash}
        self.recipe.update(dataset='LVIS-F100',num_classes=100,transformer_layers=1,
                           detector_checkpoint=str(weights_path),detector_sha256=actual_hash)
        yolo=load_yolo_checkpoint(weights_path,self.device)
        yolo.eval()
        for p in yolo.parameters():p.requires_grad_(False)
        self.adapter=getattr(adapters,ROUTE['yolo_adapter_class'])(yolo,conf_threshold=.001,iou_threshold=self.recipe['nms_iou'],max_det=300)
        self.channels=list(infer_yolo_feature_channels(yolo,640,self.device))
        if ROUTE['route']=='yolov5m':
            native=importlib.import_module('utils.general');self.nms=native.non_max_suppression;self.scale_boxes=native.scale_boxes
        else:
            self.nms=importlib.import_module('ultralytics.utils.nms').non_max_suppression
            self.scale_boxes=importlib.import_module('ultralytics.utils.ops').scale_boxes
        self.category=SemanticCOCOCategory(prior_probability=self.recipe['category_prior_probability'])
        self.roi_extractor=NativeRoIExtractor(self.channels)
        self.prior_encoder=YOLODetectionPriorEncoder(100,256)
        self.gd_query_proj=nn.Linear(256,256)
        assert confidence_target in ('geometric','conditional')
        assert prediction_mode in ('full','rescore_only','box_refine_only')
        assert confidence_mode in ('legacy','prior_residual') and max_conf_logit_delta>0
        assert box_refinement in ('main_only','cascade') and max_box_delta>0
        assert 0<=duplicate_iou<=1
        self.prediction_mode=prediction_mode
        if memory_core=='same_as_candidate' and core=='transformer':memory_core='shared_transformer'
        core_scope=('candidate_only_shared_transformer_image_memory' if memory_core=='shared_transformer'
                    else 'full_candidate_and_image_memory_replacement')
        self.recipe.update(confidence_supervision=confidence_target,candidate_core=core,memory_core=memory_core,append_policy=append_policy,association=association,duplicate_iou=float(duplicate_iou),missing=missing,
                           prediction_mode=prediction_mode,confidence_mode=confidence_mode,max_conf_logit_delta=float(max_conf_logit_delta),
                           core_scope=core_scope,
                           max_box_delta=float(max_box_delta),box_refinement=box_refinement,
                           mixer_implementation='pytorch_reference_v1',kan_grid_size=5,kan_degree=3,kan_bottleneck=288,mlp_bottleneck=728,
                           mamba_variant='bidirectional_mamba1',mamba_layers=2,mamba_state=16)
        self.union_config=UnionConfig(append_policy=append_policy,association=association,
                                      append_threshold=self.recipe['gd_min_score'],match_threshold=self.recipe['match_min_iou'],
                                      duplicate_iou=duplicate_iou)
        self.fusion=UniversalFusion(
            256,100,core=core,missing=missing,memory_core=memory_core,num_layers=1,num_heads=8,memory_tokens=2,
            confidence_mode=confidence_mode,max_conf_logit_delta=max_conf_logit_delta,
            max_box_delta=max_box_delta,box_refinement=box_refinement)
        self.calibrator=None
        self.initialization_changes=[]
        if init_policy=='conservative':self.initialize_conservatively()
        elif init_policy!='original':raise ValueError('Unknown initialization')
        self.to(self.device);self.eval()

    def initialize_conservatively(self):
        with torch.no_grad():
            for name in ['box_head','yolo_box_head','gd_box_head']:
                module=getattr(self.fusion,name);module.weight.zero_();module.bias.zero_()
            for module in self.fusion.cascade_box_heads:
                module[-1].weight.zero_();module[-1].bias.zero_()
            for name in ['cls_head','yolo_cls_head','gd_cls_head']:
                module=getattr(self.fusion,name);module.weight.mul_(.01);module.bias.zero_()
            for name in ['cls_gate_head','conf_gate_head']:
                module=getattr(self.fusion,name);module.weight.zero_()
                module.bias.copy_(module.bias.new_tensor([.9,.05,.05]).log())
        self.initialization_changes=['zero initial box/cascade deltas','classification head weight x0.01 and zero bias','class/confidence gate prior .9/.05/.05']
        self.init_policy='conservative'

    def train(self,mode=True):
        super().train(mode);self.adapter.yolo_model.eval()
        if self.calibrator is not None:self.calibrator.eval()
        return self

    def native_nms(self,raw,carry_classes=False):
        raw=raw[0] if isinstance(raw,(tuple,list)) else raw
        opts=dict(conf_thres=.001,iou_thres=self.recipe['nms_iou'],multi_label=True,max_det=300)
        if ROUTE['route']=='yolov5m':
            pred=torch.cat((raw,raw[...,5:105]),-1) if carry_classes else raw.clone()
            if carry_classes:opts['nm']=100


        else:
            pred=torch.cat((raw,raw[:,4:104]),1) if carry_classes else raw.clone()
            opts.update(nc=100,max_time_img=60)
        return self.nms(pred,**opts)

    @torch.no_grad()
    def yolo_inputs(self,images,metadata,verify_reference=False):
        images=images.to(self.device)
        if images.ndim!=4 or images.size(1)!=3 or len(images)!=len(metadata):raise ValueError('Invalid native batch')
        if images.shape[-1]%32 or images.shape[-2]%32:raise ValueError('Non-native image size')
        raw,maps=self.adapter._forward_with_feature_maps(images)
        detections=self.native_nms(raw,True)
        if verify_reference:
            actual=self.adapter.yolo_model(images)
            a=raw[0] if isinstance(raw,(tuple,list)) else raw
            b=actual[0] if isinstance(actual,(tuple,list)) else actual
            if not torch.equal(a,b):raise AssertionError('Intermediate adapter differs from direct YOLO model')
            reference=self.native_nms(actual,False)
            if not all(torch.equal(p[:,:6],q) for p,q in zip(detections,reference)):raise AssertionError('Carried class vectors changed native NMS')
        fields={k:[] for k in ['yolo_boxes','yolo_scores','yolo_raw_scores','yolo_class_ids','yolo_class_probs','yolo_detector_class_probs','yolo_batch_indices','calibrator_features']}
        pure=[];calibrated=[]
        for i,(det,meta) in enumerate(zip(detections,metadata)):
            pred=det[:,:6].clone();h,w=meta['height'],meta['width']
            self.scale_boxes(images.shape[-2:],pred[:,:4],(h,w),ratio_pad=meta['ratio_pad'])
            pure.append(pred.clone())
            valid=(pred[:,2:4]>pred[:,:2]).all(1)
            p=pred[valid];cp=det[valid,6:]
            if cp.shape!=(len(p),100):raise ValueError('Missing native class vector')
            if len(p) and not torch.equal(cp.gather(1,p[:,5].long()[:,None]).flatten(),p[:,4]):raise AssertionError('Class vector score differs from native score')
            probs=cp/cp.sum(1,keepdim=True).clamp_min(1e-6)
            boxes=p[:,:4]/p.new_tensor([w,h,w,h]);labels=p[:,5].long();scores=p[:,4].clone()
            features=p.new_empty((len(p),0))
            if self.recipe['calibrator_required']:
                from .calibrator import build_detection_calibration_features
                features=build_detection_calibration_features(boxes,probs,labels)
                if self.calibrator is not None:
                    scores,_=self.calibrator.rescore(p[:,4],features,alpha=self.recipe['calibrator_alpha'],beta=self.recipe['calibrator_beta'],score_floor=self.recipe['calibrator_floor'])
            calibrated.append(torch.cat((p[:,:4],scores[:,None],labels[:,None].to(p.dtype)),1))
            candidate_probs=probs.new_full(probs.shape,1e-6)
            candidate_probs.scatter_(1,labels[:,None],1.)
            candidate_probs=candidate_probs/candidate_probs.sum(1,keepdim=True)
            values=dict(yolo_boxes=boxes,yolo_scores=scores,yolo_raw_scores=p[:,4],yolo_class_ids=labels,
                        yolo_class_probs=candidate_probs,yolo_detector_class_probs=probs,
                        yolo_batch_indices=torch.full((len(p),),i,dtype=torch.long,device=p.device),
                        calibrator_features=features)
            for key,value in values.items():fields[key].append(value)
        out={k:torch.cat(v,0) for k,v in fields.items()}
        out.update(yolo_feature_maps=[m.detach() for m in maps],image_size=tuple(images.shape[-2:]),pure_yolo=pure,calibrated_yolo=calibrated)
        return out

    def canonical_teacher(self,teacher,metadata):
        result={k:v.to(self.device).detach() for k,v in teacher.items()}
        bi=result['gd_batch_indices']
        if bi.dtype!=torch.long or (len(bi) and (int(bi.min())<0 or int(bi.max())>=len(metadata))):raise ValueError('Invalid GD batch indices')
        if result['gd_query_embeddings'].shape!=(len(bi),256):raise ValueError('Invalid true GD decoder queries')
        if result['gd_token_logits'].shape!=(len(bi),256) or result['gd_class_probabilities'].shape!=(len(bi),100):raise ValueError('Invalid GD text/class dimensions')
        for key,value in result.items():
            if key=='gd_token_logits':
                if torch.isnan(value).any() or torch.isposinf(value).any():raise ValueError('Invalid GD text logits')
            elif not torch.isfinite(value).all():raise ValueError('Nonfinite GD teacher values')
        boxes=result['gd_boxes']
        if (boxes<0).any() or (boxes>1).any():raise ValueError('GD adapter must provide normalized continuous original xyxy')
        return result

    def build_union(self,y,t,glabels,gprobs,batch_size):
        small=Detections(y['yolo_boxes'],y['yolo_scores'],y['yolo_class_ids'],y['yolo_class_probs'],y['yolo_batch_indices'])
        large=Detections(t['gd_boxes'],t['gd_scores'],glabels,gprobs,t['gd_batch_indices'])
        out=build_union(small,large,batch_size,self.union_config)

        out['matched_gd_indices']=out['large_indices']
        out['match_valid_mask']=out['large_feature_valid']
        return out

    def fuse_inputs(self,yolo,metadata,teacher,ablation='none'):
        if ablation not in ['none','zero_gd_query','zero_yolo_roi','zero_semantic']:raise ValueError('Invalid intervention')
        t=self.canonical_teacher(teacher,metadata)
        gd_roi=t['gd_query_embeddings']
        if ablation=='zero_gd_query':gd_roi=torch.zeros_like(gd_roi)
        labels,logits,probs,semantic=self.category(gd_roi,t['gd_token_logits'],t['gd_scores'],t['gd_class_probabilities'])
        if ablation=='zero_semantic':semantic=torch.zeros_like(semantic)
        p=self.build_union(yolo,t,labels,probs,len(metadata))
        prior=self.prior_encoder(p['proposal_boxes'],p['proposal_scores'],class_probs=p['proposal_class_probs'])
        tokens,visual,rois=self.roi_extractor(yolo['yolo_feature_maps'],p['proposal_boxes'],p['proposal_batch_indices'],metadata,yolo['image_size'],ablation)
        out=self.fusion(yolo_prior_tokens=prior,yolo_roi_tokens=tokens,gd_semantic_tokens=semantic,
            gd_query_tokens=self.gd_query_proj(gd_roi),gd_boxes=t['gd_boxes'],gd_scores=t['gd_scores'],
            matched_gd_indices=p['matched_gd_indices'],valid_mask=p['match_valid_mask'],
            yolo_boxes=p['proposal_boxes'],yolo_scores=p['proposal_scores'],yolo_class_probs=p['proposal_class_probs'],yolo_class_ids=p['proposal_class_ids'],
            gd_class_logits=logits,gd_class_probs=probs,match_scores=p['match_scores'],
            proposal_source=p['proposal_source'],proposal_batch_indices=p['proposal_batch_indices'])
        out.update(p)
        if self.prediction_mode in ('rescore_only','box_refine_only'):
            out['cls_logits']=p['proposal_class_probs'].clamp_min(1e-6).log()
        if self.prediction_mode=='box_refine_only':
            out['conf_logits']=p['proposal_scores'].clamp(1e-6,1.-1e-6).logit().unsqueeze(-1)
        if self.prediction_mode=='rescore_only':
            base_boxes=p['proposal_boxes']
            out['boxes']=base_boxes
            out['cascade_boxes']=base_boxes[:,None,:].expand(-1,len(self.fusion.cascade_box_heads),-1)
            out['box_deltas']=torch.zeros_like(base_boxes)
        out.update(yolo_boxes=p['proposal_boxes'],yolo_scores=p['proposal_scores'],yolo_class_ids=p['proposal_class_ids'],
                   yolo_class_probs=p['proposal_class_probs'],yolo_batch_indices=p['proposal_batch_indices'],
                   mapped_class_logits=logits,mapped_class_probs=probs,semantic_tokens=semantic,roi_visual=visual,roi_input_boxes=rois,
                   is_gd_only=p['proposal_source'].eq(1))
        return out

    def forward(self,images,metadata,teacher,ablation='none',allow_uncalibrated=False):
        if self.recipe['calibrator_required'] and self.calibrator is None and not allow_uncalibrated:raise ValueError('Primary fusion requires fitted calibrator on every route')
        yolo=self.yolo_inputs(images,metadata)
        return self.fuse_inputs(yolo,metadata,teacher,ablation)

    @torch.no_grad()
    def postprocess(self,output,metadata):



        preserve_detector_union = True
        if preserve_detector_union and all(key in output for key in ('proposal_boxes', 'proposal_class_ids', 'prior_conf_logits')):
            proposal_boxes = output['proposal_boxes']
            proposal_scores = output['prior_conf_logits'].sigmoid().float().flatten()
            proposal_labels = output['proposal_class_ids'].long()
        else:
            probs=output['cls_logits'].softmax(-1);best,proposal_labels=probs.max(-1)
            proposal_boxes=output['boxes'];proposal_scores=best*output['conf_logits'].sigmoid().flatten()
        result=[]
        for i,meta in enumerate(metadata):
            select=output['proposal_batch_indices']==i
            boxes=proposal_boxes[select].clamp(0,1)*proposal_scores.new_tensor([meta['width'],meta['height']]*2)
            sc=proposal_scores[select];lb=proposal_labels[select]
            valid=torch.isfinite(boxes).all(1)&torch.isfinite(sc)&(sc>=self.recipe['postprocess_score'])&(boxes[:,2:]>boxes[:,:2]).all(1)
            boxes,sc,lb=boxes[valid],sc[valid],lb[valid]
            keep=batched_nms(boxes,sc,lb,self.recipe['postprocess_iou'])[:300]
            result.append(torch.cat((boxes[keep],sc[keep,None],lb[keep,None].to(sc.dtype)),1))
        return result

    def to_checkpoint(self,scope,extra=None):
        if self.recipe['calibrator_required'] and self.calibrator is None:raise ValueError('Missing required calibrator')
        state={k:v.detach().cpu() for k,v in self.state_dict().items() if not k.startswith('adapter.') and not k.startswith('calibrator.')}
        return dict(artifact_schema=ROUTE['artifact_schema'],route=ROUTE['route'],recipe=self.recipe,init_policy=self.init_policy,
                    scope=scope,trainable_state=state,calibrator=None if self.calibrator is None else self.calibrator.to_checkpoint(),
                    yolo_weights_sha256=self.detector_identity['sha256'],gd_weights_sha256=ROUTE['gd_weights_sha256'],
                    source_sha256={p.name:sha256(p) for p in ROOT.glob('*.py')},extra=extra or {})

    def load_checkpoint(self,checkpoint):
        if checkpoint['artifact_schema']!=ROUTE['artifact_schema'] or checkpoint['route']!=ROUTE['route'] or checkpoint['recipe']!=self.recipe:raise ValueError('Incompatible Transformer artifact')
        for k in ['yolo_weights_sha256','gd_weights_sha256']:
            if checkpoint[k]!=(self.detector_identity['sha256'] if k=='yolo_weights_sha256' else ROUTE[k]):raise ValueError('Detector identity mismatch')
        if (checkpoint['calibrator'] is not None)!=self.recipe['calibrator_required']:raise ValueError('Calibrator scope mismatch')
        if self.recipe['calibrator_required']:
            from .calibrator import DetectionScoreCalibrator
            self.calibrator=DetectionScoreCalibrator.from_checkpoint(checkpoint['calibrator'],self.device)
        own={k:v for k,v in self.state_dict().items() if not k.startswith('adapter.') and not k.startswith('calibrator.')}
        if set(own)!=set(checkpoint['trainable_state']):raise ValueError('Incomplete original Transformer state')
        self.load_state_dict(checkpoint['trainable_state'],strict=False)
        self.init_policy=checkpoint['init_policy'];self.eval()
