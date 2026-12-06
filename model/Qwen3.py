
import torch


from dataclasses import dataclass

@dataclass
class QwenConfig:
    num_hidden_layers: int = 28
    hidden_size: int = 1024

    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 151936
    intermediate_size: int = 3072
    rms_norm_eps: float = 1e-6
    rope_theta: int = 1000000
    max_position_embeddings: int = 32768

class Qwen3MLP(torch.nn.Module):
    def __init__(self, config: QwenConfig):
        super().__init__()
        self.gate_proj = torch.nn.Linear(in_features=config.hidden_size, out_features=config.intermediate_size, bias=False)
        self.up_proj = torch.nn.Linear(in_features=config.hidden_size, out_features=config.intermediate_size, bias=False)
        self.down_proj = torch.nn.Linear(in_features=config.intermediate_size, out_features=config.hidden_size, bias=False)
        self.act_fn = torch.nn.SiLU()

    def forward(self, x):
        # [N, 1024] -> [N, 1024]
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

class Qwen3RMSNorm(torch.nn.Module):
    def __init__(self, eps:float, dim: int):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(dim))

    def extra_repr(self):
      return f"{tuple(self.weight.shape)}, eps={self.eps}"

    def forward(self, x):
        x = x * torch.rsqrt(x.pow(2).mean(dim = -1, keepdim=True) + self.eps)
        return x * self.weight



class Qwen3Attention(torch.nn.Module):
    def __init__(self, config: QwenConfig):
        super().__init__()
        self.config = config
        self.q_proj = torch.nn.Linear(in_features=config.hidden_size, out_features=config.num_attention_heads * config.head_dim,bias=False)
        self.k_proj = torch.nn.Linear(in_features=config.hidden_size, out_features=config.num_key_value_heads * config.head_dim, bias=False)
        self.v_proj = torch.nn.Linear(in_features=config.hidden_size, out_features=config.num_key_value_heads * config.head_dim, bias=False)
        self.o_proj = torch.nn.Linear(in_features= config.num_attention_heads * config.head_dim, out_features=config.hidden_size,bias=False)
        self.q_norm = Qwen3RMSNorm(config.rms_norm_eps, config.head_dim)
        self.k_norm = Qwen3RMSNorm(config.rms_norm_eps, config.head_dim)
        self.rotary_emb = Qwen3RotaryEmbedding(config)

    def forward(self, x):
        # x[B, 1024]
        B, T, _ = x.shape
        postion = torch.arange(0, T)
        q = self.q_proj(x)
        q = q.reshape(B, T ,self.config.num_attention_heads, self.config.head_dim)
        q = self.q_norm(q)
        q = self.rotary_emb(q, postion)
        q = q.transpose(1,2)


        k = self.k_proj(x)
        k = k.reshape(B, T, self.config.num_key_value_heads, self.config.head_dim)
        k = k.repeat_interleave(2, dim=2)
        k = self.k_norm(k)
        k = self.rotary_emb(k, postion)
        k = k.transpose(1,2)

        tril = torch.tril(torch.ones(T, T))
        scores  = (q @ k.transpose(-1, -2)) * (self.config.head_dim ** -0.5)
        scores  = scores.masked_fill(tril == 0, float("-inf"))
        scores  = torch.nn.functional.softmax(scores ,dim=-1)

        v = self.v_proj(x)
        v = v.reshape(B, T, self.config.num_key_value_heads, self.config.head_dim)
        v = v.repeat_interleave(2, dim=2)
        v = v.transpose(1,2)


        out = scores @ v
        out = out.transpose(1, 2)
        out = out.reshape(B, T, -1)
        out = self.o_proj(out)
        return out


class Qwen3RotaryEmbedding(torch.nn.Module):
    def __init__(self, config: QwenConfig):
        super().__init__()
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta
        rope_list = torch.tensor([
            self.rope_theta ** -(i / (config.head_dim / 2))
            for i in range(int(config.head_dim / 2))
        ], dtype=torch.float)

        positon = torch.arange(config.max_position_embeddings)

        self.angles = torch.outer(positon, rope_list)



    def forward(self,x: torch.Tensor, postion: torch.Tensor):
        B, T, H, D  = x.shape

        x_front = x[:, :, :, :self.head_dim//2]
        x_back  = x[:, :, :, self.head_dim//2:]

        # [0 - postion] 的角度
        rope_cos = torch.cos(self.angles[postion,:].unsqueeze(-2))
        rope_sin = torch.sin(self.angles[postion,:].unsqueeze(-2))

        x_front_temp = x_front * rope_cos - x_back * rope_sin
        x_back_temp = x_front * rope_sin + x_back * rope_cos

        x = torch.cat([x_front_temp, x_back_temp], dim=-1)

        return x


class Qwen3DecoderLayer(torch.nn.Module):
    def __init__(self, config: QwenConfig):
        super().__init__()
        self.self_attn = Qwen3Attention(config)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.rms_norm_eps, config.hidden_size)
        self.post_attention_layernorm = Qwen3RMSNorm(config.rms_norm_eps, config.hidden_size)


    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x



class Qwen3Model(torch.nn.Module):
    def __init__(self, config: QwenConfig):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(config.vocab_size,config.hidden_size)
        self.layers = torch.nn.ModuleList([
            Qwen3DecoderLayer(config)
            for i in range(config.num_hidden_layers)
        ])
        self.norm = Qwen3RMSNorm(config.rms_norm_eps,config.hidden_size)

    def forward(self,x):
        x = self.embed_tokens(x)  # token-> []
        for atten_layer in self.layers:
            x = atten_layer(x)
        x = self.norm(x)
        return x


class Qwen3ForCausalLM (torch.nn.Module):
    def __init__(self, config: QwenConfig):
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = torch.nn.Linear(in_features=config.hidden_size, out_features=config.vocab_size, bias = False)

    def forward(self,x):
        return self.lm_head(self.model(x))



if __name__ == "__main__":
    qwen_config = QwenConfig()

    model = Qwen3ForCausalLM(qwen_config)
    input_ids = torch.tensor([
                                [11, 25, 38, 42],
                                [11, 25, 38, 42]
                            ],
                            dtype=torch.long)
    x = model(input_ids)
    # emmbding_test = Qwen3RotaryEmbedding(qwen_config)

    # emmbding = torch.nn.Embedding(1024,128)
    # input_ids = emmbding(input_ids)
    # x = emmbding_test(input_ids)
