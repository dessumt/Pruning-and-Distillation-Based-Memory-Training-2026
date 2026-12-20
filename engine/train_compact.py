"""Unchanged BC+MemUP and action-KD recovery loop with physically smaller layers."""
import train,compact
if __name__=='__main__':
    train.load_model=compact.load_model
    train.sparsity=compact.summary
    train.main()
