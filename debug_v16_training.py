
import jax
import jax.numpy as jnp
from jax import random
import qspn_v16 as v16
import harder_tasks

def debug_v16():
    print("Debugging v16 on Identity Task...")
    key = random.PRNGKey(42)
    task = harder_tasks.trivial_identity_task(key)
    config = v16.Config(
        d_model=64,
        n_symbols=task.n_symbols,
        base_lr=0.05  # Explicitly set LR
    )
    key = random.PRNGKey(42)
    state = v16.init(key, config)
    
    n_train = len(task.inputs)
    steps_per_epoch = n_train
    
    print(f"Training on {n_train} examples...")
    
    for epoch in range(20):
        epoch_loss = 0.0
        
        for i in range(steps_per_epoch):
            k, key = random.split(key)
            inp = task.inputs[i]
            tgt = task.targets[i]
            
            state, loss = v16.step(state, inp, tgt, k, config)
            epoch_loss += loss
            
        print(f"Epoch {epoch}: Loss = {epoch_loss/steps_per_epoch:.5f}")
        
        # Test trace
        test_inp = task.inputs[0]
        test_tgt = task.targets[0]
        pred = v16.predict(state, test_inp, config)
        print(f"  Tgt: {jnp.argmax(test_tgt)} Pred: {jnp.argmax(pred)} Raw: {pred[:3]}...")
        
    # Final Eval
    correct = 0
    for i in range(len(task.test_inputs)):
        inp = task.test_inputs[i]
        tgt = task.test_targets[i]
        pred = v16.predict(state, inp, config)
        if jnp.argmax(pred) == jnp.argmax(tgt):
            correct += 1
            
    print(f"Final Test Accuracy: {correct/len(task.test_inputs):.2%}")

if __name__ == "__main__":
    debug_v16()
