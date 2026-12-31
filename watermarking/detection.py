import torch
import scipy
import numpy as np

def _validate_token_ids(tokens,vocab_size):
    if not isinstance(tokens,torch.Tensor):
        tokens = torch.as_tensor(tokens)
    if tokens.numel() == 0:
        return
    min_id = int(torch.min(tokens))
    max_id = int(torch.max(tokens))
    if min_id < 0 or max_id >= vocab_size:
        raise ValueError(
            "token ids must be in [0, %d), got range [%d, %d]" % (vocab_size, min_id, max_id)
        )

def permutation_test(tokens,vocab_size,n,k,seed,test_stat,n_runs=100,max_seed=100000):
    _validate_token_ids(tokens,vocab_size)

    generator = torch.Generator()
    generator.manual_seed(int(seed))

    test_result = test_stat(tokens=tokens,
                            n=n,
                            k=k,
                            generator=generator,
                            vocab_size=vocab_size)
    count = 0
    for run in range(n_runs):
        pi = torch.randperm(vocab_size)
        tokens = torch.argsort(pi)[tokens]
        
        seed = torch.randint(high=max_seed,size=(1,)).item()
        generator.manual_seed(int(seed))
        null_result = test_stat(tokens=tokens,
                                n=n,
                                k=k,
                                generator=generator,
                                vocab_size=vocab_size,
                                null=True)
        # assuming lower test values indicate presence of watermark
        count += int(null_result <= test_result)
    
    # Phipson and Smyth (2010): (count + 1) / (n_runs + 1) is never 0
    return torch.tensor((count + 1) / (n_runs + 1))

def fast_permutation_test(tokens,vocab_size,n,k,seed,test_stat,null_results):
    _validate_token_ids(tokens,vocab_size)

    generator = torch.Generator()
    generator.manual_seed(int(seed))

    test_result = test_stat(tokens=tokens,
                            n=n,
                            k=k,
                            generator=generator,
                            vocab_size=vocab_size)
    count = torch.searchsorted(null_results,test_result,right=True)
    p_val = (count + 1) / (len(null_results) + 1)
    return p_val

def phi(tokens,n,k,generator,key_func,vocab_size,dist,null=False,normalize=False):
    if null:
        tokens = torch.unique(tokens, return_inverse=True,sorted=False)[1]
        eff_vocab_size = torch.max(tokens) + 1
    else:
        eff_vocab_size = vocab_size

    xi,pi = key_func(generator,n,vocab_size,eff_vocab_size)
    tokens = torch.argsort(pi)[tokens]
    if normalize:
        tokens = tokens.float() / vocab_size
    
    A = adjacency(tokens,xi,dist,k)
    closest = torch.min(A,axis=1)[0]

    return torch.min(closest)

def adjacency(tokens,xi,dist,k):
    m = len(tokens)
    n = len(xi)

    A = torch.empty(size=(m-(k-1),n))
    for i in range(m-(k-1)):
        for j in range(n):
            A[i][j] = dist(tokens[i:i+k],xi[(j+torch.arange(k))%n])

    return A
