"""Original recovery loop for either component and either pruning type."""
import core
import compact
import cnn_core_v6
import train

def describe(model, masks):
    if not masks:
        return compact.summary(model)
    if set(masks) == {'cnn.7.weight'}:
        return cnn_core_v6.sparsity(model, masks)
    return core.sparsity(model, masks)

if __name__ == '__main__':
    train.load_model = compact.load_model
    train.sparsity = describe
    train.main()
