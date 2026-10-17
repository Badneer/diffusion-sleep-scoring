```mermaid
x_t = [x1, x2]       t
      │              │
      └──── concatenate ────┐
                            ↓
                     [x1, x2, t]
                            ↓
                    Linear: 3 → 128
                            ↓
                       BatchNorm
                            ↓
                          ReLU
                            ↓
                  Linear: 128 → 128
                            ↓
                       BatchNorm
                            ↓
                          ReLU
                            ↓
                  Linear: 128 → 128
                            ↓
                       BatchNorm
                            ↓
                          ReLU
                            ↓
                    Linear: 128 → 2
                            ↓
                  predicted score
                    [s1, s2]
```