# SD card da Orange Pi Zero 3 — passo a passo

O pacote do projeto já está pronto (`edge_pacote.tar.gz`, 343 MB, com todos os modelos n em ONNX e NCNN, o m 640, as 160 imagens de teste e os scripts). O que **não** existe ainda é a imagem do sistema: o SD card leva só o Armbian, e o pacote vai depois pela rede.

## 1. Gravar o sistema (no PC) — feito em 25/11

1. Baixe o **Armbian para Orange Pi Zero 3**, versão **Debian 12 Bookworm, Minimal/IOT** (sem desktop): https://www.armbian.com/orange-pi-zero-3/
   - Use Bookworm, não Trixie: o `setup_pi.sh` instala `cpufrequtils`, que não existe mais no Debian 13.
2. Cartão de 16 GB ou mais (classe A1/U3 de preferência).
3. Grave (troque `/dev/sdX` pelo cartão; confira com `lsblk` antes!):
   ```bash
   xzcat Armbian_*Orangepizero3*bookworm*minimal*.img.xz | sudo dd of=/dev/sdX bs=4M status=progress conv=fsync
   ```
   Ou use o balenaEtcher.

## 2. Primeiro boot

**Imagem usada:** a oficial da Orange Pi, `Orangepizero3_1.0.4_debian_bookworm_server_linux6.1.31` (Debian 12, como o Armbian Bookworm; o setup funciona igual).

1. Cartão na placa, **cabo de rede** no roteador, fonte USB-C de 5 V / 2 A ou mais.
2. Reserve o IP no roteador e entre: `ssh orangepi@<ip>` (senha `orangepi`). O usuário `orangepi` tem `sudo`. Troque a senha com `passwd`.
3. Se quiser Wi-Fi depois: `sudo nmtui`.

## 3. Copiar o pacote e preparar (do PC)

```bash
cd <pasta-do-repositorio>
scp edge_pacote.tar.gz orangepi@<ip>:~
ssh -t orangepi@<ip> 'tar xzf edge_pacote.tar.gz && bash edge_pacote/setup_pi.sh'
```

Use `ssh -t`: o setup chama `sudo`, que pede a senha e precisa de um terminal. Sem o `-t`, ele para com "a terminal is required". Leva uns 10 a 20 minutos (apt + pip).

O setup instala Python, onnxruntime, ncnn e OpenCV num venv (`~/sar-venv`), liga o chrony (relógio sincronizado), fixa o governor em `performance` e cria 1 GB de swap. No fim ele imprime `OK onnxruntime ... | ncnn ...`; se não imprimir, pare aqui.

Na última linha, confira se aparece `governor: performance`. Se aparecer outro (`ondemand`, `schedutil`), fixe na mão antes do benchmark (vale até reiniciar):

```bash
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```

## 4. Rodar o benchmark (na placa)

1. Teste rápido primeiro (alguns minutos):
   ```bash
   cd ~/edge_pacote && N=30 REPS=1 bash rodar_bench_pi.sh
   ```
2. Execução completa (leva algumas horas; o `nohup` mantém rodando se o SSH cair). Acompanhe com `tail -f ~/edge_pacote/bench.log`:
   ```bash
   cd ~/edge_pacote && nohup bash rodar_bench_pi.sh > bench.log 2>&1 &
   ```
3. Copie o resultado de volta:
   ```bash
   scp orangepi@<ip>:~/edge_pacote/resultados/bench_orangepi.csv results/
   ```

## 5. Depois, com a placa ainda ligada

- Ponta a ponta até a estação local (RTX 4060) e a nuvem: `bash rodar_bench_estacao.sh http://<ip-do-pc>:7860 "estacao wifi"` e o mesmo com a URL do Hugging Face Space.

## Cuidados

- Dissipador na placa: o H618 esquenta e reduz o clock; o `bench.py` grava a temperatura, então confira se não houve throttling.
- O m 640 FP32 usa ~0,5 GB de RAM; com 1 GB de placa, rode-o por último (o script já faz isso).
- O m 1024 não está no pacote (192 GFLOPs, inviável na borda); ele é o candidato a modelo da nuvem.
