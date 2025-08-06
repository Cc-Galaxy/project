# 这两个文档构成了强化学习基线项目中策略网络的核心组件，主要处理离散和连续动作空间的概率分布生成。
from util import *
from methods.net_tools import *

# 修改了 PyTorch 的 Normal 分布，使其 log_probs 和 entropy 方法在处理多维动作时
# （例如，连续控制中的多个关节）能够正确地对最后一个维度求和。mode 方法被设置为返回均值。
FixedNormal = torch.distributions.Normal
log_prob_normal = FixedNormal.log_prob
FixedNormal.log_probs = lambda self, actions: log_prob_normal(self, actions).sum(-1, keepdim=True)
entropy = FixedNormal.entropy
FixedNormal.entropy = lambda self: entropy(self).sum(-1)
# mode 方法被设置为返回均值。
FixedNormal.mode = lambda self: self.mean

# 这是一个自定义的分布，用于处理多个离散动作选择的情况。例如，如果一个智能体需要同时从几个不同的类别中各选择一个动作，这个分布会很有用。
# 它将多个 torch.distributions.Categorical 组合起来。
# 实现了多个独立类别分布的组合，用于 UGV 的离散动作（选择停靠点和操作类型）。
class MultiCategorical(torch.distributions.Distribution):
    def __init__(self, dists: List[torch.distributions.Categorical]):
        super().__init__(validate_args=False)
        self.dists = dists

    def log_prob(self, value):
        ans = []
        for d, v in zip(self.dists, torch.split(value, 1, dim=-1)):
            ans.append(d.log_prob(v.squeeze(-1)))
        return torch.stack(ans, dim=-1).sum(dim=-1, keepdim=True)

    def entropy(self):
        return torch.stack([d.entropy() for d in self.dists], dim=-1).sum(dim=-1)

    def sample(self, sample_shape=torch.Size()):
        return torch.stack([d.sample(sample_shape) for d in self.dists], dim=-1)

# 这是一个 nn.Module，它接收一个输入张量 (feature)，通过一个线性层和 Sigmoid 函数（这里使用 Sigmoid 可能需要注意，因为 Categorical 的 probs 通常是通过 Softmax 生成的，或者直接传入 logits。
# 不过，它后续乘以了 x_mask，并且直接将结果传递给 torch.distributions.Categorical(probs=...)，这意味着线性层的输出被视为每个动作的概率，这在某些情况下是可行的，但通常 logits 更常见），然后根据 choice_num_list 将输出分割成几部分，
# 为每个部分创建一个 Categorical 分布，并最终返回一个 MultiCategorical 实例。

class MultiCategorical_Generator(nn.Module):
    def __init__(self, input_size, choice_num_list: List[int]):
        super().__init__()
        init_ = lambda m: init(m,
                               nn.init.orthogonal_,
                               lambda x: nn.init.constant_(x, 0),
                               gain=0.01)
        self.choice_num_list = choice_num_list
        output_size = sum(self.choice_num_list)
        self.linear = nn.Sequential(
            init_(nn.Linear(input_size, output_size)),
            nn.Sigmoid(),
        )

    def forward(self, x, x_mask):
        x = self.linear(x)
        x = torch.mul(x, x_mask)
        start = 0
        ans = []
        for n in self.choice_num_list:
            ans.append(torch.distributions.Categorical(probs=x[:, start:start + n]))
            start += n
        return MultiCategorical(ans)
# 个神经网络模块，输入特征，输出一个对角高斯分布 (FixedNormal) 实例，用于 UAV 的连续动作。
# 这是一个 nn.Module，用于生成具有对角协方差矩阵的高斯分布，常用于连续动作空间。它包含一个用于预测动作均值 (fc_mean) 的线性层和一个可学习的偏差项 (logstd) 来表示动作的对数标准差。均值和对数标准差都通过了 tanh 激活函数，
# 这通常意味着动作空间被归一化到了 [-1, 1] 的范围。
class DiagGaussian(nn.Module):
    def __init__(self, input_size, output_size):
        super(DiagGaussian, self).__init__()
        init_ = lambda m: init(m,
                               init_normc_,
                               lambda x: nn.init.constant_(x, 0))
        # 均值(fc_mean)和标准差(logstd)均经过tanh激活，限制输出范围至[-1,1]。这假设动作空间已归一化，否则可能需调整激活函数。
        self.fc_mean = nn.Sequential(
            init_(nn.Linear(input_size, output_size)),
        )
        # AddBias 用于可学习的logstd偏置，适配不同输入维度（如全连接/卷积层）。
        self.logstd = AddBias(torch.zeros(output_size, dtype=torch.float32))

    def forward(self, x):
        action_mean = self.fc_mean(x)
        action_mean = torch.tanh(action_mean)
        zeros = torch.zeros(action_mean.size(), device=x.device)
        action_logstd = self.logstd(zeros)
        action_logstd = torch.tanh(action_logstd)
        return FixedNormal(action_mean, action_logstd.exp())
