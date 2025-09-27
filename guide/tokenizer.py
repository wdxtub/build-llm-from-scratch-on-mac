from importlib.metadata import version
import tiktoken
from torch.utils.data import Dataset, DataLoader
import torch

# 在项目根目录
# uv run prepare/tokenizer.py 

# 第一步：把文本编码成整数
print("tiktoken 版本:",version("tiktoken"))

tokenizer = tiktoken.get_encoding("cl100k_base")

text = (
    "每个人都有每个人的不幸，和每个人的幸福，谁能说自己的不幸不会是幸福呢。女人的幸福是找一个好男人，好男人会不会是自己的丈夫呢。<|endoftext|>"
    "女人是有性欲的，而且是比男人还要强的，一旦暴露出来，女人的力量也是无穷的。女人要小心，漂亮的女人更要小心，漂亮的少妇更要小心，因为少妇弄了就弄了，也不会有什么后患，一个少妇去告别人强奸的很少，反而会弄得自己身败名裂。<|endoftext|>"
)

integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
print(integers)
strings = tokenizer.decode(integers)
print(strings)


# 第二步：生成用于训练模型的数据集，格式为 input-output pairs，也就是预测下一个 token，这里我们写一个类来处理

class GPTDataset(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i+max_length]
            target_chunk = token_ids[i+1:i+1+max_length]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))
    
    def __len__(self):
        """
        获取对象的长度
        
        返回值:
            int: input_ids列表的长度
        """
        return len(self.input_ids)
    
    def __getitem__(self, idx):
        """
        获取指定索引位置的输入ID和目标ID对。
        
        参数:
            idx (int): 要获取的数据项的索引位置
            
        返回:
            tuple: 包含两个元素的元组，第一个元素是input_ids[idx]，第二个元素是target_ids[idx]
        """
        return self.input_ids[idx], self.target_ids[idx]
    
# 第三步：创建数据加载器
def create_dataloader(txt, batch_size=4, max_length=256, stride=128, shuffle=True, drop_last=True, num_workers=0):
    """
    创建用于GPT模型训练的数据加载器
    
    参数:
        txt (str): 输入的文本数据
        batch_size (int): 每个批次的样本数量，默认为4
        max_length (int): 每个序列的最大长度，默认为256
        stride (int): 序列滑动窗口的步长，默认为128
        shuffle (bool): 是否打乱数据顺序，默认为True
        drop_last (bool): 是否丢弃最后一个不完整的批次，默认为True
        num_workers (int): 数据加载使用的进程数，默认为0
    
    返回:
        DataLoader: 配置好的数据加载器对象
    """
    # 初始化tokenizer并创建数据集
    tokenizer = tiktoken.get_encoding("cl100k_base")
    dataset = GPTDataset(txt, tokenizer, max_length, stride)
    
    # 创建并返回数据加载器
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, num_workers=num_workers)

    return dataloader

dataloader = create_dataloader(text, batch_size=2, max_length=4, stride=1, shuffle=False)
data_iter = iter(dataloader)
first_batch = next(data_iter)
print(first_batch)
second_batch = next(data_iter)
print(second_batch)

# 第四步：创建词嵌入，带绝对单词位置编码（GPT 使用的方法）
vocab_size = tokenizer.n_vocab
output_dim = 256
token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
inputs, targets = next(data_iter)
print("Token IDs:\n", inputs)
print("\nInputs shape:\n", inputs.shape)
token_embeddings = token_embedding_layer(inputs)
print(token_embeddings.shape)
context_length = 4 # 和 max length 相同
pos_embedding_layer = torch.nn.Embedding(context_length, output_dim)
pos_embeddings = pos_embedding_layer(torch.arange(context_length))
print(pos_embeddings.shape)
input_embeddings = token_embeddings + pos_embeddings
print(input_embeddings.shape)

