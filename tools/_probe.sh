echo '== whoami/host =='
whoami; hostname; uname -a
echo '== gpu =='
nvidia-smi -L 2>&1 | head -20
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv 2>&1 | head -10
echo '== python =='
which python3 python 2>&1; python3 --version 2>&1
echo '== torch =='
python3 -c 'import torch;print("torch",torch.__version__,"cuda",torch.cuda.is_available(),torch.version.cuda)' 2>&1 | tail -3
echo '== pip pkgs =='
python3 -m pip list 2>/dev/null | grep -iE 'torch|transformers|safetensors|vllm|flash|numpy|tokenizers|pytest'
echo '== hw =='
nproc; free -g | head -2; df -h ~ | tail -1
echo '== home =='
ls -la ~ | head -30
echo '== conda =='
which conda 2>/dev/null; conda env list 2>/dev/null | head; ls -d ~/miniconda3 ~/anaconda3 /opt/conda 2>/dev/null