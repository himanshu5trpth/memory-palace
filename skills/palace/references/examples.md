# Memory Palace Reference Examples

## 1. Storing a Scoped Semantic Decision
```bash
palace --room apollo-api --allow-write remember \
  --kind semantic \
  --title "Gateway Protocol" \
  --content "Use OpenAPI 3.1 for external partners." \
  --tags api,architecture
```

## 2. Time-Travel Query (`as-of`)
```bash
palace --room apollo-api as-of "API preference" --valid-at 2026-02-10T12:00:00Z --budget 200
```

## 3. Verifiable Cascade Erasure (`forget`)
```bash
palace --room apollo-api --allow-erase forget mem-s1-pii --format json
```
