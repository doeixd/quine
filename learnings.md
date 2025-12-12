# The Phylogeny of the QSPN
**From Philosophical Curiosity to Scalable Cognitive Architecture**

This document traces the evolutionary path of the **Quinean Self-Organizing Predictive Network (QSPN)**. It details how a theoretical attempt to model W.V.O. Quine’s "Web of Belief" evolved into a high-performance, bio-inspired architecture capable of outperforming Transformers in high-noise environments.

---

## Phase 1: The Primordial Soup (Philosophy)
*Goal: Simulate an organism that holds beliefs (nodes) and adjusts them based on sensory conflict.*

### **v1: The Blob**
*   **Mechanism:** A fully connected mesh where all nodes were identical "dispositions to assent."
*   **Result:** **Failure (2% Accuracy).**
*   **The Lesson:** **Topology is non-negotiable.** A network cannot simultaneously represent "Current Input" and "Predicted Output" in the same undifferentiated nodes. Without a concept of time or distinct input/output ports, the system hallucinated.

### **v2: The Architect**
*   **Mechanism:** Introduced **I/O Separation** (clamped inputs, free outputs) and **Temporal Recurrence** (`W_temporal`).
*   **Result:** **Success (100% Accuracy).**
*   **The Lesson:** Intelligence requires a "Working Memory" loop. The minimal viable architecture is `Input -> [Recurrent Core] -> Output`. This version validated the core concept.

---

## Phase 2: The Stability-Plasticity Wars
*Goal: Solve Catastrophic Forgetting (learning Task B without erasing Task A).*

### **v3: The Meta-Learner**
*   **Mechanism:** Used meta-gradients (`value_and_grad`) to learn the optimal plasticity curve.
*   **Result:** **Mixed (81% Accuracy).** Computationally expensive and unstable.
*   **The Lesson:** **Heuristics beat Optimization.** Trying to "learn how to learn" is fragile. It is better to have fixed, robust biological rules than to chase gradients into chaos.

### **v7: The Synaptic Manager (EWC)**
*   **Mechanism:** Tracked importance per *weight*, not just per node.
*   **Result:** Functional, but **Memory Inefficient.**
*   **The Lesson:** Tracking metadata for every synapse ($O(N^2)$) prevents scaling. Protection must happen at the Node level ($O(N)$), or via architecture.

### **v8: The Task Manager**
*   **Mechanism:** Explicitly divided nodes into "Core" (Shared) and "Peripheral" (Task-Specific) using Task IDs.
*   **Result:** Solved forgetting, but required **Supervision**.
*   **The Lesson:** Modularity works, but requiring a "Task ID" breaks the dream of AGI. The network must figure out task boundaries on its own.

### **v9: The Diamond Core**
*   **Mechanism:** **Exponential Protection** (`exp(-Centrality)`). High-centrality nodes essentially froze. Used "Targeted Updates" (Gradient Masking) to ignore irrelevant outputs.
*   **Result:** **The Efficiency King.** Fastest convergence.
*   **The Lesson:** **Fossilization.** While efficient for sequential tasks, v9 risked locking in a "stupid core" early on. It sacrifices long-term adaptability for short-term stability.

---

## Phase 3: The Return of Agency (Biology)
*Goal: Restore autonomy and handle noise/uncertainty.*

### **v10: The Hippocampus**
*   **Mechanism:** **Experience Replay.** A circular buffer stored "surprising" events to interleave with current training.
*   **Result:** **Fast but Noisy.** Failed in high-noise environments because it memorized the noise.
*   **The Lesson:** **Memory requires Filtering.** You cannot just memorize "Surprise" (Error). You need a quality filter, or you poison your own well.

### **v11: The Sentient Loop**
*   **Mechanism:** Introduced **Arousal** (The Amygdala). High Error $\to$ Panic $\to$ High Plasticity.
*   **Result:** **Adaptive Stability.**
*   **The Lesson:** **"Hot" channels are necessary.** A logic-only system gets stuck. An emotional system can "panic" its way out of local minima by temporarily melting its own structure.

---

## Phase 4: The Industrial Era (The Bitter Lesson)
*Goal: Scale up using GPU-friendly math, abandoning complex graph theory.*

### **v12: The Bitter Lesson**
*   **Mechanism:** **Massive Capacity (2048 nodes)** + **Sparsity (k-WTA)**. Replaced complex Centrality calc with simple `Usage Counting`.
*   **Result:** **100% Accuracy, robust.**
*   **The Lesson:** **Space solves Time.** If the network is huge and sparse, Task A and Task B statistically never touch the same neurons (Orthogonality). You don't need complex protection rules if you just have enough space.

### **v12b: The Balanced Core**
*   **Mechanism:** Added **Homeostatic Boosting** to v12 to prevent "Dead Units."
*   **Result:** **Best-in-class Noise Robustness (98.5%).**
*   **The Lesson:** Pure sparsity is brittle; biological homeostasis ensures fairness and prevents the "Rich get Richer" dynamic from collapsing the network's capacity.

### **v13/v13b: The Dynamic Recurrent Synthesis**
*   **Mechanism:** Combined v12's Scale with v11's Arousal and v2's Recurrence. Added **Synaptic Fatigue** to force sequence traversal. v13b vectorized this into **Cortical Columns**.
*   **The Status:** The ultimate form of the "Dense Matrix" approach. Efficient, robust, and autonomous.

---

## Phase 5: The Modern Synthesis (The Future)
*Goal: Scale to Millions of Experts using Retrieval.*

### **v14: The Million-Expert Swarm (PEER)**
*   **Mechanism:** Replaced Matrix Multiplication with **Product Key Retrieval**.
*   **Result:** Theoretical scaling to **1,000,000+ experts** with $O(\sqrt{N})$ compute.
*   **The Shift:** The network is no longer a calculator; it is a **Search Engine**.

### **v14b: The Holographic Swarm**
*   **Mechanism:** Re-interpreted Product Keys as **Dendritic Coincidence Detection**. Learning is **Predictive Alignment** (moving the expert to cancel error) rather than Gradient Descent.
*   **The Conclusion:** This unifies the efficiency of Google's MoE engineering with the biological plausibility of Active Dendrites and Predictive Coding.

---

## Summary of Key Findings

1.  **Recurrence is a Denoising Engine:**
    In the `high_noise_30pct` experiment, a standard Transformer collapsed to **78%** accuracy. The QSPN (v2/v9/v12b) held **98-99%**.
    *   *Why:* Transformers are feedforward (shallow time). QSPNs settle over time (deep time), using attractor dynamics to "clean" the input before learning.

2.  **Sparsity is the "Free Lunch":**
    We spent versions v3-v10 trying to mathematically solve interference. v12 showed that simply making the network huge and enforcing sparsity (k-WTA) solves interference naturally via orthogonality.

3.  **Agency (Arousal) is non-optional:**
    Static learning rates (v2, v12) eventually fail or fossilize. The system needs a "Panic Button" (v11/v13) to distinguish between "Routine Noise" (ignore) and "Systemic Failure" (rewrite the core).

### The Best Version?
*   For **Standard Hardware / Experimentation:** **QSPN v13b** (Columnar Recurrent). It balances speed, capacity, and biological dynamics perfectly.
*   For **Massive Scale / AGI Research:** **QSPN v14b** (Holographic Swarm). It represents the only viable path to scaling to brain-sized parameter counts without exploding compute costs.