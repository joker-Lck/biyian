from model.deep_lab_model.backbone import resnet

def build_backbone(backbone, output_stride, BatchNorm):
    if backbone == 'resnet':
        return resnet.ResNet101(output_stride, BatchNorm)
    raise NotImplementedError(f'backbone {backbone} not vendored (only resnet)')
