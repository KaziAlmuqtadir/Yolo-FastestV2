import argparse

import torch
import model.detector
import utils.utils


def export_to_onnx(cfg, weights_path, output_path, device=None):
    """Load a trained checkpoint and export it to ONNX (2 output tensors, one per FPN scale)."""
    if device is None:
        device = torch.device("cpu")

    net = model.detector.Detector(cfg["classes"], cfg["anchor_num"], True, True).to(device)
    net.load_state_dict(torch.load(weights_path, map_location=device))
    net.eval()

    test_data = torch.rand(1, 3, cfg["height"], cfg["width"]).to(device)
    torch.onnx.export(net,                       #model being run
                     test_data,                 # model input (or a tuple for multiple inputs)
                     output_path,               # where to save the model (can be a file or file-like object)
                     export_params=True,        # store the trained parameter weights inside the model file
                     opset_version=11,          # the ONNX version to export the model to
                     do_constant_folding=True,  # whether to execute constant folding for optimization
                     dynamo=False)              # use the legacy TorchScript exporter (no onnxscript dependency)
    return output_path


if __name__ == '__main__':
    #指定训练配置文件
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='',
                        help='Specify training profile *.data')
    parser.add_argument('--weights', type=str, default='',
                        help='The path of the .pth model to be transformed')

    parser.add_argument('--output', type=str, default='./model.onnx',
                        help='The path where the onnx model is saved')

    opt = parser.parse_args()
    cfg = utils.utils.load_datafile(opt.data)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    export_to_onnx(cfg, opt.weights, opt.output, device=device)
