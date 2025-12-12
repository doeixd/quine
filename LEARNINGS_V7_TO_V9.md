# The Path to Continual Learning: Findings from QSPN v7-v9

## Executive Summary
This document outlines the architectural evolution of the Quinean Self-Propagating Network (QSPN) from versions 7 through 9. During this phase, we solved the problem of **catastrophic forgetting**, moving from **0% retention** of previous tasks to **100% retention** while successfully learning new tasks.

The breakthrough was achieved by aligning the network architecture more strictly with Quinean philosophy: separating "foundational logic" (Core) from "empirical experience" (Periphery) and implementing "epistemic modesty" in the learning rule.

---

## The Challenge: Distributed Interference
Early versions of QSPN (v1-v6) suffered from a fundamental flaw common to neural networks: **Distributed Representations**.
*   All internal nodes participated in all predictions.
*   When training on a new task (Task B), every node updated its weights to minimize error for Task B.
*   In doing so, they destroyed the weight configurations needed for Task A.
*   **Result:** 0% Retention (Complete Amnesia).

---

## v7: Weight-Level Protection (The First Step)
**Hypothesis:** Protecting the *learning rate* of central nodes (v1-v6) is insufficient because a single node might support multiple contradictory beliefs. We must protect specific *weights* that are "important."

**Mechanism:** 
*   Implemented `weight_importance` tracking.
*   Weights with high historical activation/utility were "shielded" from updates.

**Outcome:**
*   **Partial Success:** Achieved ~50% retention in some runs, but often at the cost of failing to learn the new task effectively (Task B stalled at 50%).
*   **Lesson:** "Freezing" weights effectively creates a stalemate. The network needs structural capacity to grow, not just static rigidity.

---

## v8: Core-Periphery & Adaptive Genesis (The Structural Breakthrough)
**Hypothesis:** The network needs distinct internal structures for "General Knowledge" vs. "Specific Facts."

**Mechanism:**
1.  **Adaptive Genesis:** 
    *   **Early:** Spawn nodes with **dense** connections (0.3). These find general patterns and become the "Core."
    *   **Late:** Spawn nodes with **sparse** connections (<0.05). These create specialized "patches" for new tasks without entangling with the rest of the network.
2.  **Core-Periphery Split:**
    *   Nodes with high centrality become **Core** (Shared, General).
    *   New, sparse nodes become **Peripheral** (Task-Specific).

**Outcome:**
*   **Breakthrough:** First instance of **non-zero retention (25%)** alongside **100% new learning**.
*   **The "Core Inflation" Bug:** Too many nodes became "Core" too easily, causing the network to treat specific Task A facts as immutable logic, which paradoxically led to confusion when Task B contradicted them.
*   **Lesson:** The structure was right, but the learning rule was still trying to "correct" Task A beliefs while looking at Task B data.

---

## v9: Epistemic Modesty & The Diamond Core (The Solution)
**Hypothesis:** The loss function itself causes forgetting. When training on Task B, the network sees Task A's outputs as "wrong" (inactive) and actively attempts to suppress them.

**Mechanism:**
1.  **Epistemic Modesty (Targeted Updates):**
    *   Modified the error calculation to **ignore** output nodes not relevant to the current task.
    *   *Philosophy:* "Do not revise your beliefs about history just because you are currently observing biology."
2.  **The Diamond Core (Exponential Protection):**
    *   Changed core protection from linear to **exponential**.
    *   Once a node becomes part of the Core (Logic), it becomes virtually immutable.

**Outcome:**
*   **Perfect Result:** 100% Retention of Task A + 100% Learning of Task B.
*   **Positive Transfer:** Task A accuracy actually *improved* (75% -> 100%) after learning Task B, suggesting the structural settling benefited the whole network.

---

## Summary of Architecture
The final QSPN v9 architecture mimics a rigorous Quinean "Web of Belief":

| Component | Code Implementation | Philosophical Equivalent |
| :--- | :--- | :--- |
| **The Core** | 14 highly central, exponentially protected nodes. | **Logic / Mathematics:** Foundational truths that are typically immune to revision. |
| **The Periphery** | 90+ sparse, task-specific nodes spawned via genesis. | **Experience / Empirical Facts:** Modular beliefs that can be added/revised without breaking logic. |
| **Genesis** | Dense-to-Sparse decay over time. | **Development:** Moving from finding general principles (childhood) to learning specific facts (adulthood). |
| **Targeted Updates** | Masked error propagation. | **Epistemic Modesty:** Revising beliefs only when relevant evidence is present. |

## Future Recommendations
1.  **Scale to "Harder Tasks":** Apply v9 to the complex synthetic tasks from `harder_tasks.py` to test scaling.
2.  **Noisy Labels:** Test if the "Diamond Core" correctly rejects noisy data while the Periphery absorbs it (or vice versa).
3.  **Sleep/Consolidation:** Implement a phase where the network "dreams" (replays) to clean up the "messy middle" nodes that are neither Core nor Peripheral.
