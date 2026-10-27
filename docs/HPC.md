# Check GPU availabilty

```
for q in gpuv100 gpua100 gpua10 gpua40 gpul40s gpuh100; do
    classstat "$q"
done
```

```
nodestat -g gpuv100
nodestat -g gpua100
nodestat -g gpua10
nodestat -g gpua40
nodestat -g gpul40s
nodestat -g gpuh100
```

# Transfer results from HPC to local

```
scp -i "$env:USERPROFILE\.ssh\gbar" -r "s253777@transfer.gbar.dtu.dk:~/diffusion-sleep-scoring/results/." "E:\Github\diffusion-sleep-scoring\hpc_results\"
```
