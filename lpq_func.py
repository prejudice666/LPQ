import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
import math


def LSQ_initializer(x, Qparms, Qn, Qp, quantizer):
    dev = x.device
    Qp_on_device = torch.tensor(Qp, dtype=torch.float).to(dev)

    if "init_scale" in Qparms.keys():
        scale = Qparms["init_scale"]
    else:
        scale = torch.tensor(0.0).to(dev)

    scale     = torch.max(scale, 2 * x.detach().abs().mean() / math.sqrt(Qp_on_device))
    
    Qparms["init_scale"] = scale

class RoundToEven(Function):
    @staticmethod
    def forward(ctx, input):
        return torch.round(input)

    @staticmethod
    def backward(ctx, grad_output):
        return torch.ones(grad_output.shape).type_as(grad_output)

round = RoundToEven.apply


# 有符号对称
class qSigned_sym(Function):
    @staticmethod
    def forward(ctx, x, log2_t, bit_width):
        bit_max = 2.**(bit_width - 1)
        n = -bit_max
        p = bit_max - 1
        s = log2_t / bit_max

        x_div_s = x / s
        q = torch.clamp(round(x_div_s), n, p) * s

        ctx.save_for_backward(x_div_s)
        ctx.other = n,p,bit_max
        return q

    @staticmethod
    def backward(ctx, grad_output):
        x_div_s= ctx.saved_tensors[0]
        n, p, bit_max = ctx.other
        rounded = round(x_div_s)
        # diff = (x_div_s - rounded)/bit_max
        # scale = 1 + 0.001*torch.sign(grad_output)*diff
        cmp0 = (n <= rounded) & (rounded <= p)
        cmp1 = rounded < n
        cmp2 = rounded > p
        grad_s = (rounded - x_div_s) * cmp0 + n * cmp1 + p * cmp2
        #grad_log_2_t = math.log(2) * grad_s * s
        grad_log_2_t = grad_s / bit_max
        #grad_x = (cmp0 *0.1)
        grad_x = (cmp0 *1.0)
        return grad_output * grad_x, grad_output * grad_log_2_t, None 
    
qsigned_sym = qSigned_sym.apply

# 有符号非对称
class qSigned_asym(Function):
    @staticmethod
    def forward(ctx, x, log2_t, bit_width,beta):
        bit_max = 2.**(bit_width - 1)
        n = -bit_max
        p = bit_max - 1
        s = log2_t / bit_max

        x_div_s = (x-beta) / s
        q = torch.clamp(round(x_div_s), n, p) * s + beta

        ctx.save_for_backward(x_div_s)
        ctx.other = n,p,bit_max
        return q

    @staticmethod
    def backward(ctx, grad_output):
        x_div_s= ctx.saved_tensors[0]
        n, p, bit_max = ctx.other
        rounded = round(x_div_s)
        cmp0 = (n <= rounded) & (rounded <= p)
        cmp1 = rounded < n
        cmp2 = rounded > p
        grad_s = (rounded - x_div_s) * cmp0 + n * cmp1 + p * cmp2
        grad_log_2_t = grad_s / bit_max
        grad_beta = (1 - (cmp0 * 1.0))
        grad_x = (cmp0 * 1.0)
        return grad_output * grad_x, grad_output * grad_log_2_t, None,grad_output * grad_beta  
    
qsigned_asym = qSigned_asym.apply

# 无符号对称
class unqSigned_sym(Function):
    @staticmethod
    def forward(ctx, x, log2_t, bit_width):
        bit_max = 2.**(bit_width)
        n = 0
        p = bit_max - 1
        s = log2_t / bit_max

        x_div_s = x / s 
        q = torch.clamp(round(x_div_s), n, p) * s

        ctx.save_for_backward(x_div_s)
        ctx.other = n,p,bit_max
        return q

    @staticmethod
    def backward(ctx, grad_output):
        x_div_s= ctx.saved_tensors[0]
        n, p, bit_max = ctx.other
        rounded = round(x_div_s)
        cmp0 = (n <= rounded) & (rounded <= p)
        cmp1 = rounded < n
        cmp2 = rounded > p
        grad_s = (rounded - x_div_s) * cmp0 + n * cmp1 + p * cmp2

        grad_log_2_t = grad_s / bit_max
        grad_x = (cmp0 * 1.0)
        return grad_output * grad_x, grad_output * grad_log_2_t, None 
    
unqsigned_sym = unqSigned_sym.apply

# 无符号非对称
class unqSigned_asym(Function):
    @staticmethod
    def forward(ctx, x, log2_t, bit_width,beta):
        bit_max = 2.**(bit_width)
        n = 0
        p = bit_max - 1
        s = log2_t / bit_max

        x_div_s = (x-beta) / s
        q = torch.clamp(round(x_div_s), n, p) * s + beta

        ctx.save_for_backward(x_div_s)
        ctx.other = n,p,bit_max
        return q

    @staticmethod
    def backward(ctx, grad_output):
        x_div_s= ctx.saved_tensors[0]
        n, p, bit_max = ctx.other
        rounded = round(x_div_s)

        cmp0 = (n <= rounded) & (rounded <= p)
        cmp1 = rounded < n
        cmp2 = rounded > p
        grad_s = (rounded - x_div_s) * cmp0 + n * cmp1 + p * cmp2

        grad_log_2_t = grad_s / bit_max
        grad_beta = (1 - (cmp0 * 1.0))
        grad_x = (cmp0 * 1.0)
        return grad_output * grad_x, grad_output * grad_log_2_t, None ,grad_output * grad_beta  
    
unqsigned_asym = unqSigned_asym.apply

# 有符号对称per channel
class qSigned_sym_per_channel(Function):
    @staticmethod
    def forward(ctx, x, log2_t, bit_width):
        """
        Per-channel symmetric quantization for activations or weights.
        
        Args:
            x: Input tensor (e.g., activations or weights).
            log2_t: Per-channel scaling factor in log2 format (shape: [C] for activations, [out_c] for weights).
            bit_width: Bit width for quantization.
        """
        # Calculate per-channel scaling factor (s)
        bit_max = 2.** (bit_width - 1)  # Maximum value for symmetric quantization
        s = log2_t / bit_max  # Shape: [C] or [out_c]
        
        s = s.view(-1, 1, 1, 1)  

        #import ipdb;ipdb.set_trace()
        # Quantization
        x_div_s = x / s  # Scale input
        n = -bit_max  # Minimum quantized value
        p = bit_max - 1  # Maximum quantized value
        q = torch.clamp(torch.round(x_div_s), n, p) * s  # Quantize and de-quantize
        
        # Save for backward
        ctx.save_for_backward(x_div_s)
        ctx.other = n, p, bit_max
        return q

    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass for per-channel symmetric quantization.
        """
        x_div_s = ctx.saved_tensors[0]
        n, p, bit_max = ctx.other
        
        # Gradient calculation
        rounded = torch.round(x_div_s)
        cmp0 = (n <= rounded) & (rounded <= p)  # Mask for values within quantization range
        cmp1 = rounded < n  # Mask for values below quantization range
        cmp2 = rounded > p  # Mask for values above quantization range
        
        # Gradient for input (x)
        grad_x = cmp0 * 1.0  # Gradient is 1.0 for values within range, else 0
        
        # Gradient for scaling factor (log2_t)
        grad_s = (rounded - x_div_s) * cmp0 + n * cmp1 + p * cmp2  # Per-channel gradient
        grad_log2_t = grad_s / bit_max
        
        
        return grad_output * grad_x, (grad_output * grad_log2_t).sum(dim=(1,2,3)), None
    
qsigned_sym_per_channel = qSigned_sym_per_channel.apply

# 有符号非对称 per channel
class qSigned_asym_per_channel(Function):
    @staticmethod
    def forward(ctx, x, log2_t, bit_width,beta):
        bit_max = 2.**(bit_width - 1)
        n = -bit_max
        p = bit_max - 1
        s = log2_t / bit_max
        #import ipdb;ipdb.set_trace()
        s = s.view(1, -1, 1, 1)  # 形状: [1, C, 1, 1]
        beta = beta.view(1, -1, 1, 1)  # 形状: [1, C, 1, 1]
        x_div_s = (x-beta) / s
        q = torch.clamp(round(x_div_s), n, p) * s + beta

        ctx.save_for_backward(x_div_s)
        ctx.other = n,p,bit_max
        return q

    @staticmethod
    def backward(ctx, grad_output):
        x_div_s= ctx.saved_tensors[0]
        n, p, bit_max = ctx.other
        rounded = round(x_div_s)
        #diff = (x_div_s - rounded)/bit_max
        #scale = 1 + 0.001*torch.sign(grad_output)*diff
        cmp0 = (n <= rounded) & (rounded <= p)
        cmp1 = rounded < n
        cmp2 = rounded > p
        grad_s = (rounded - x_div_s) * cmp0 + n * cmp1 + p * cmp2
        #grad_log_2_t = math.log(2) * grad_s * s
        grad_log_2_t = (grad_s / bit_max)
        grad_beta = (1 - (cmp0 * 1.0))
        grad_x = (cmp0 * 1.0)
        #import ipdb;ipdb.set_trace()
        return grad_output * grad_x, (grad_output * grad_log_2_t).sum(dim=(0, 2, 3)), None,(grad_output * grad_beta).sum(dim=(0, 2, 3))
    
qsigned_asym_per_channel = qSigned_asym_per_channel.apply

# 无符号对称per channel
class unqSigned_sym_per_channel(Function):
    @staticmethod
    def forward(ctx, x, log2_t, bit_width):
        """
        Per-channel symmetric quantization for activations or weights.
        
        Args:
            x: Input tensor (e.g., activations or weights).
            log2_t: Per-channel scaling factor in log2 format (shape: [C] for activations, [out_c] for weights).
            bit_width: Bit width for quantization.
        """
        # Calculate per-channel scaling factor (s)
        bit_max = 2.** (bit_width)  # Maximum value for symmetric quantization
        s = log2_t / bit_max  # Shape: [C] or [out_c]
        
        s = s.view(1, -1, 1, 1)  

        #import ipdb;ipdb.set_trace()
        # Quantization
        x_div_s = x / s  # Scale input
        n = 0  # Minimum quantized value
        p = bit_max - 1  # Maximum quantized value
        q = torch.clamp(torch.round(x_div_s), n, p) * s  # Quantize and de-quantize
        
        # Save for backward
        ctx.save_for_backward(x_div_s)
        ctx.other = n, p, bit_max
        return q

    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass for per-channel symmetric quantization.
        """
        x_div_s = ctx.saved_tensors[0]
        n, p, bit_max = ctx.other
        
        # Gradient calculation
        rounded = torch.round(x_div_s)
        cmp0 = (n <= rounded) & (rounded <= p)  # Mask for values within quantization range
        cmp1 = rounded < n  # Mask for values below quantization range
        cmp2 = rounded > p  # Mask for values above quantization range
        
        # Gradient for input (x)
        grad_x = cmp0 * 1.0  # Gradient is 1.0 for values within range, else 0
        
        # Gradient for scaling factor (log2_t)
        grad_s = (rounded - x_div_s) * cmp0 + n * cmp1 + p * cmp2  # Per-channel gradient
        grad_log2_t = grad_s / bit_max
        
        
        return grad_output * grad_x, (grad_output * grad_log2_t).sum(dim=(0,2,3)), None
    
unqsigned_sym_per_channel = unqSigned_sym_per_channel.apply

def get_layers_from_txt(txt_path, num):
    with open(txt_path, 'r') as file:
        lines = file.readlines()
    
    for i, line in enumerate(lines):
        if line.strip() == str(num):
            layers_line = lines[i + 2]
            if layers_line.startswith("4-bit layers:"):
                layers_str = layers_line.split(":")[1].strip()
                layers_list = eval(layers_str)
                #import ipdb;ipdb.set_trace()
                return layers_list
    return None

def fro_bn(model):
    for name, module in model.named_modules():
        if isinstance(module, nn.BatchNorm2d):
            for param in module.parameters():
                param.requires_grad = False  

def unfro(model):
    for name, module in model.named_modules():
        if hasattr(module, 's_weight'):
            module.s_weight.requires_grad = True
            module.weight.requires_grad = True

            module.s_input.requires_grad = True
            if module.act_asym and ~module.act_unsigned:
                module.beta_input.requires_grad = True

        if isinstance(module, nn.BatchNorm2d):
            for param in module.parameters():
                param.requires_grad = True  
 
            
def mix_pref(model,layer_path,layer_num,layer_len):
    if layer_len is not None:
        lowbit_layer_list=get_layers_from_txt(layer_path,layer_num)[:layer_len]
    else:
        lowbit_layer_list=get_layers_from_txt(layer_path,layer_num)
    
    wlayer=0
    alayer=0
    for name, module in model.named_modules():
        if hasattr(module, 's_weight'):
            if name+'w' in lowbit_layer_list:
                module.weight_bit_width = 4
                wlayer+=1
            else:
                module.s_weight.requires_grad = False
                module.weight.requires_grad = False
            if name+'a' in lowbit_layer_list:
                module.input_bit_width = 4
                alayer+=1
            else:
                module.s_input.requires_grad = False
                if module.act_asym and ~module.act_unsigned:
                   module.beta_input.requires_grad = False
            if name in lowbit_layer_list:
                #print(f"{name} weight is 4-bit")
                wlayer+=1
                alayer+=1
                module.weight_bit_width = 4
                module.input_bit_width = 4
        if isinstance(module, nn.BatchNorm2d):
            for param in module.parameters():
                param.requires_grad = False  

    print(f"4-bit layer num:{len(lowbit_layer_list)},w num:{wlayer},a num:{alayer}")

def mix_pre(model,layer_path,layer_num,layer_len):
    if layer_len is not None:
        lowbit_layer_list=get_layers_from_txt(layer_path,layer_num)[:layer_len]
    else:
        lowbit_layer_list=get_layers_from_txt(layer_path,layer_num)
    
    wlayer=0
    alayer=0
    for name, module in model.named_modules():
        if hasattr(module, 's_weight'):
            if name+'w' in lowbit_layer_list:
                module.weight_bit_width = 4
                wlayer+=1
    
            if name+'a' in lowbit_layer_list:
                module.input_bit_width = 4
                alayer+=1
           
            if name in lowbit_layer_list:
                wlayer+=1
                alayer+=1
                module.weight_bit_width = 4
                module.input_bit_width = 4
        
    print(f"4-bit layer num:{len(lowbit_layer_list)},w num:{wlayer},a num:{alayer}")

def all_4_bit(model):

    for name, module in model.named_modules():
        if hasattr(module, 's_weight'):
            module.weight_bit_width = 4
            module.input_bit_width = 4
        
            print(f"layer {name} set to 4 bit")

def init_quant_param(model):
    for name, module in model.named_modules():
        if hasattr(module, 's_weight'):
            module.init_input_p=True
            if module.w_per_channel:
                max_1 = torch.amax(module.weight.abs(), dim=(1, 2, 3))  
            else:
                max_1 = torch.tensor([module.weight.abs().flatten().max().data])
            s = max_1.to(module.weight.device)
            module.s_weight =  torch.nn.Parameter(s)


class myConv2d(nn.Conv2d):
    def __init__(self, 
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding=0,
                 dilation=1,
                 groups=1,
                 bias=True,
                 padding_mode='zeros',
                 input_bit_width=8,
                 weight_bit_width=8,
                 bias_bit_width=8,
                 quant=True,
                 quant_bias=False,
                 act_asym=True,
                 act_unsigned=False,
                 w_per_channel=True,
                 a_per_channel=True):
        super(myConv2d, self).__init__(in_channels=in_channels,
                         out_channels=out_channels,
                         kernel_size=kernel_size,
                         stride=stride,
                         padding=padding,
                         dilation=dilation,
                         groups=groups,
                         bias=bias,
                         padding_mode=padding_mode)

        self.quant = quant
        self.quant_bias = quant_bias
        self.act_asym = act_asym
        self.act_unsigned = act_unsigned
        self.w_per_channel = w_per_channel
        self.a_per_channel = a_per_channel

        if self.quant:
            self.input_bit_width = input_bit_width
            self.weight_bit_width = weight_bit_width
            
            self.init_input_p = False

            if self.w_per_channel:
                self.s_weight = nn.Parameter(torch.zeros(out_channels))
            else:
                self.s_weight = nn.Parameter(torch.zeros(1)) 

            if self.a_per_channel:  
                self.s_input = nn.Parameter(torch.ones(in_channels))
                if self.act_asym and ~self.act_unsigned:
                    self.beta_input = nn.Parameter(torch.zeros(in_channels))
            else:
                self.s_input = nn.Parameter(torch.ones(1))
                if self.act_asym and ~self.act_unsigned:
                    self.beta_input = nn.Parameter(torch.zeros(1))

            if self.quant_bias and self.bias is not None:
                self.bias_bit_width = bias_bit_width
                self.s_bias = nn.Parameter(torch.zeros(1)) 
                self.beta_bias = nn.Parameter(torch.zeros(1))  
        
        #self.inputs = None
        #self.act = None

    def forward(self, x):
        if self.quant:
            if self.init_input_p:
                x = x.to(torch.float32)
                if self.a_per_channel:
                    max_per_channel = torch.amax(x, dim=(0, 2, 3))  
                    min_per_channel = torch.amin(x, dim=(0, 2, 3))  
                    if self.act_asym:
                        if self.act_unsigned:
                            beta = min_per_channel
                            s_input = (max_per_channel - min_per_channel)
                        else:
                            beta = (max_per_channel + min_per_channel) / 2.0
                            s_input = (max_per_channel - min_per_channel) / 2.0
                        
                        self.s_input = nn.Parameter(s_input.to(x.device)) 
                        self.beta_input = nn.Parameter(beta.to(x.device))  
                    else:
                        s_input = max_per_channel
                        self.s_input = nn.Parameter(s_input.to(x.device)) 
                else:
                    max_1 = torch.tensor([x.flatten().max().data])
                    if self.act_asym:
                        min_1 = torch.tensor([x.flatten().min().data])
                        if self.act_unsigned:
                            b = min_1.to(x.device)
                            s = (max_1 - min_1).to(x.device)
                        else:
                            b = ((max_1 + min_1) / 2.0).to(x.device)
                            max_0 = torch.tensor([(x - b).abs().flatten().max().data])
                            s = max_0.to(x.device)
                        self.s_input = nn.Parameter(s) 
                        self.beta_input = nn.Parameter(b)  
                    else: 
                        s = (max_1).to(x.device)
                        self.s_input = nn.Parameter(s) 
                self.init_input_p = False

            if self.a_per_channel:
                if self.act_unsigned:
                    q_x = unqsigned_sym_per_channel(x, self.s_input, self.input_bit_width)
                else:
                    q_x = qsigned_asym_per_channel(x, self.s_input, self.input_bit_width, self.beta_input)
            else:
                if self.act_asym:
                    if self.act_unsigned:
                        q_x = unqsigned_asym(x, self.s_input, self.input_bit_width, self.beta_input)
                    else:
                        q_x = qsigned_asym(x, self.s_input, self.input_bit_width, self.beta_input)
                else:
                    q_x = unqsigned_sym(x, self.s_input, self.input_bit_width)

            if self.w_per_channel:
                q_weight = qsigned_sym_per_channel(self.weight, self.s_weight, self.weight_bit_width).to(q_x.dtype)
            else:
                q_weight = qsigned_sym(self.weight, self.s_weight, self.weight_bit_width).to(q_x.dtype)

            if self.bias is not None:
                if self.quant_bias:
                    q_bias = qsigned_asym(self.bias, self.s_bias, self.bias_bit_width, self.beta_bias)
                else: 
                    q_bias = self.bias.to(q_x.dtype)
            else:
                q_bias = None

        else:
            q_x = x
            q_weight = self.weight
            q_bias = self.bias
        #self.inputs=q_x.detach().clone()
        q_conv = F.conv2d(q_x, q_weight.to(q_x.dtype), q_bias, self.stride, self.padding, self.dilation, self.groups)

        return q_conv
