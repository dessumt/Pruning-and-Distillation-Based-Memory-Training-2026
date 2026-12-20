"""Unchanged simulator policy and success metric; compact model loading only."""
import evaluate,compact
if __name__=='__main__':
    evaluate.load_model=compact.load_model
    evaluate.main()
