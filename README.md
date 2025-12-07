# CAUSAL-CISP Framework (CIFAR-10)

Causal-CISP is a framework developed to enhance the safety, reliability, and interpretability of Federated Learning systems. Instead of using many separate defenses, it combines three ideas into one framework. First, it uses causal reasoning (CIAA) to figure out which clients are behaving suspiciously by checking how their updates actually affect the model. Second, it uses adaptive encryption (HEDTS) that changes its security strength based on how trustworthy each client is reducing unnecessary communication cost. Third, it applies a trust-based incentive system (GTIPM) that boosts the influence of reliable clients while reducing the impact of those that behave poorly or contribute low-quality updates. Across varied datasets and challenging non-IID settings, Causal-CISP consistently maintains strong accuracy, prevents attacks, safeguards privacy, and does so without triggering false detections. Overall, it provides a practical and dependable way to defend FL systems from poisoning, backdoors, and free-riding attacks.

Components:
-> CSRI (Causal Separation Representation Isolation)
-> HEDTS (Hybrid Encryption–Dynamic Trust Scaling)
-> CIAA (Causal Intervention–Driven Adversary Attribution)
-> GTIPM (Global Trust–Influenced Probabilistic Aggregation Model)


