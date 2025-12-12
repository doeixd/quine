"""Debug script to check accuracy calculation"""
import jax
import jax.numpy as jnp
from jax import random

from qspn_v2 import Config, initialize_network, step, get_output_predictions
from text_prediction import simple_english_task

print('Debugging accuracy calculation...')
print()

# Create task
task = simple_english_task(n_steps=500)
print(f'Task: {task.name}')
print(f'Chars: {task.n_chars}')
print(f'Sample: {task.sample_text[:50]}')
print()

# Create config
config = Config(
    max_nodes=96,
    n_symbols=task.n_chars,
)

# Initialize
key = random.PRNGKey(42)
key, init_key = random.split(key)
state = initialize_network(init_key, config)

# Train for a bit
print('Training for 100 steps...')
for i in range(100):
    key, step_key = random.split(key)
    current_input = task.inputs[i % len(task.inputs)]
    target = task.targets[i % len(task.inputs)]
    homeostatic_state = jnp.array([0.5, 0.5])
    state = step(state, current_input, target, homeostatic_state, config, step_key)

# Now test predictions
print()
print('Testing predictions after training:')
correct = 0
for i in range(20):
    key, step_key = random.split(key)
    pos = i % len(task.inputs)
    current_input = task.inputs[pos]
    target = task.targets[pos]
    
    current_char_idx = int(jnp.argmax(current_input))
    target_char_idx = int(jnp.argmax(target))
    current_char = task.idx_to_char.get(current_char_idx, '?')
    target_char = task.idx_to_char.get(target_char_idx, '?')
    
    homeostatic_state = jnp.array([0.5, 0.5])
    state = step(state, current_input, target, homeostatic_state, config, step_key)
    
    output_preds = get_output_predictions(state, config)
    pred_idx = int(jnp.argmax(output_preds))
    pred_char = task.idx_to_char.get(pred_idx, '?')
    
    is_correct = pred_idx == target_char_idx
    if is_correct:
        correct += 1
    
    mark = 'Y' if is_correct else 'N'
    print(f'  Step {i}: "{current_char}" -> "{target_char}" (pred: "{pred_char}") {mark}')

print(f'\nAccuracy: {correct}/20 = {correct/20:.1%}')

# Check if the issue is that the output is just memorizing position
print('\n\nChecking if output nodes reflect the target pattern:')
print('Output node values after settling:')
output_start = config.n_symbols
output_end = 2 * config.n_symbols
for i in range(min(10, config.n_symbols)):
    print(f'  Output[{i}] = {float(state.values[output_start + i]):.3f}')
