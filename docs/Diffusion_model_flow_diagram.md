```mermaid
---
config:
  theme: neutral
  look: classic
---
flowchart TD

    A["Dataset: real clean samples x0 ~ p_data"]

    A --> B["Training phase"]

    subgraph TRAIN["Training"]
        B --> C["Sample one clean example x0"]
        C --> D["Sample random time t"]
        D --> E["Sample Gaussian noise epsilon ~ N(0,I)"]
        E --> F["Create noisy sample xt = mu_t(x0) + sigma_t * epsilon"]

        F --> G["Known training targets"]
        G --> H1["Noise target: epsilon"]
        G --> H2["Conditional score target: -(xt - mu_t(x0))/sigma_t^2"]
        H2 --> H3["Equivalent form: -epsilon/sigma_t"]

        F --> I["Input to neural network: (xt, t)"]

        I --> J1["Option 1: score network s_theta(xt,t)"]
        I --> J2["Option 2: noise network epsilon_theta(xt,t)"]

        J1 --> K1["Loss: compare s_theta with score target"]
        J2 --> K2["Loss: compare epsilon_theta with true epsilon"]

        K1 --> L["Update network parameters theta"]
        K2 --> L
    end

    L --> M["After training, network has learned how noisy samples should be corrected"]

    M --> N["Generation / sampling phase"]

    subgraph GEN["Generation"]
        N --> O["Sample xT ~ N(0,I)"]
        O --> P["Current state: xt at time t"]
        P --> Q["Feed (xt, t) into trained network"]

        Q --> R1["If score model: get s_theta(xt,t)"]
        Q --> R2["If noise model: get epsilon_theta(xt,t)"]
        R2 --> R3["Convert to score if needed"]

        R1 --> S["Use predicted score in reverse update"]
        R3 --> S

        S --> T["Step backward: xt -> x_t-s"]
        T --> U{"Reached t = 0?"}
        U -- No --> P
        U -- Yes --> V["Output x0-like generated sample"]
    end
```