```mermaid
---
config:
  theme: neutral
  look: classic
---
flowchart TD
    A["Clean batch X₀"] --> B["Sample random times t"]
    B --> C["Forward SDE"]
    A --> C
    C --> D["Noisy samples Xₜ"]
    C --> E["Actual noise ε"]
    D --> F["Neural network"]
    B --> F
    F --> G["Predicted noise ε̂"]
    E --> H["MSE loss"]
    G --> H
    H --> I["Backpropagation"]
    I --> J["Optimizer updates θ"]
    J --> K["Next batch"]
```