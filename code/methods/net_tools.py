from util import *

# 包含神经网络相关的工具函数，如权重初始化、层定义等。

# AddBias: 一个简单的 nn.Module，用于给输入张量添加一个可学习的偏置项。这在 DiagGaussian 中用于创建可学习的 logstd。
class AddBias(nn.Module):
    def __init__(self, bias):
        super(AddBias, self).__init__()
        self._bias = nn.Parameter(bias.unsqueeze(1))

    def forward(self, x):
        if x.dim() == 2:
            bias = self._bias.t().view(1, -1)
        else:
            bias = self._bias.t().view(1, -1, 1, 1)

        return x + bias

# 一个权重初始化函数，用于初始化神经网络模块的权重和偏置。
def init(module, weight_init, bias_init, gain=1):
    weight_init(module.weight.data, gain=gain)
    bias_init(module.bias.data)
    return module

# 一种特定的权重初始化方法 (normalized initialization)，有时用于强化学习。
def init_normc_(weight, gain=1):
    weight.normal_(0, 1)
    weight *= gain / torch.sqrt(weight.pow(2).sum(1, keepdim=True))

# 一个 nn.Module，用于将多维输入展平为二维，常用于卷积层之后连接全连接层。
class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)

# 一个函数，用于在训练过程中根据迭代次数和预设的衰减率动态调整学习率。
def adjust_learning_rate(optimizer, lr, iter_id):
    lr = get_global_dict_value('method_conf')['lr'] * \
         get_global_dict_value('method_conf')['decay_rate'] ** \
         max(0, iter_id - get_global_dict_value('method_conf')['decay_start_iter_id'])
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr
