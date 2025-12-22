import jax
import jax.numpy as jnp
from jax import random
import qspn_v19_1 as v19_1
import harder_tasks

def verify_v19_1():
    key = random.PRNGKey(42)
    key, task_key = random.split(key)
    
    # Create sanity_simple_pattern task
    tasks = harder_tasks.create_sanity_check_tasks(task_key)
    task = [t for t in tasks if t.name == "sanity_simple_pattern"][0]
    
    print(f"Verifying v19.1 on task: {task.name}")
    
    l0_cfg = v19_1.LevelConfig(
        n_symbols=task.n_symbols,
        n_state=32,
        d_model=task.n_symbols + 32 + 32,
        n_experts=128,
        active_k=4,
        lr_fast=0.1,
        lr_slow=0.02,
        state_decay=0.9,
        usage_threshold=5.0,
        n_context=32
    )
    l1_cfg = v19_1.LevelConfig(
        n_symbols=32,
        n_state=32,
        d_model=32 + 32 + 0,
        n_experts=64,
        active_k=4,
        lr_fast=0.1,
        lr_slow=0.02,
        state_decay=0.9,
        usage_threshold=5.0,
        n_context=0
    )
    config = v19_1.Config(level_0=l0_cfg, level_1=l1_cfg, temporal_window=10)
    
    key, init_key = random.split(key)
    state = v19_1.init(init_key, config)
    
    n_epochs = 15
    n_train = len(task.inputs)
    steps_per_epoch = min(200, n_train)
    
    for epoch in range(n_epochs):
        epoch_loss = 0.0
        for i in range(steps_per_epoch):
            pos = (epoch * steps_per_epoch + i) % n_train
            inp = task.inputs[pos]
            tgt = task.targets[pos]
            state, loss = v19_1.step(state, inp, tgt, config)
            epoch_loss += loss
        if epoch % 5 == 0:
            print(f"Epoch {epoch}, Loss: {epoch_loss/steps_per_epoch:.6f}")
            
    # Evaluation
    test_correct = 0
    test_total = 0
    n_test = len(task.test_inputs)
    eval_steps = min(500, n_test)
    
    for i in range(eval_steps):
        inp = task.test_inputs[i]
        tgt = task.test_targets[i]
        pred = v19_1.predict(state, inp, config)
        if jnp.argmax(pred) == jnp.argmax(tgt):
            test_correct += 1
        test_total += 1
        
    acc = test_correct / test_total
    print(f"Final Accuracy on {task.name}: {acc:.2%}")
    
    if acc > 0.90:
        print("SUCCESS: v19.1 preserves v18 performance on simple patterns.")
    else:
        print("FAILURE: v19.1 performance is low.")

if __name__ == "__main__":
    verify_v19_1()
