# Orange Pi Zero 3: do SD card ao benchmark

Passo a passo para preparar a placa e reproduzir as medidas da borda. O SD card leva só o sistema operacional; os modelos, as imagens de teste e os scripts vão depois pela rede, num pacote montado no PC.

## 1. Montar o pacote (no PC)

Com os modelos já exportados em `models/` (ver o README, seção 3.3) e as imagens de teste em `data/sard/images/test/`:

```bash
bash edge/montar_pacote.sh     # gera edge_pacote/ e edge_pacote.tar.gz
```

O pacote leva os modelos `n` em ONNX e NCNN, o `m` 640 em ONNX, as 160 imagens de teste e os scripts da placa.

## 2. Gravar o sistema (no PC)

1. Baixe uma imagem **Debian 12 (Bookworm) para Orange Pi Zero 3**, versão servidor/minimal, sem desktop: a do Armbian (https://www.armbian.com/orange-pi-zero-3/) ou a oficial da Orange Pi. As medidas do projeto usaram a oficial, `Orangepizero3_1.0.4_debian_bookworm_server_linux6.1.31`.
   - Use o Debian 12, não o 13: o `setup_pi.sh` instala o `cpufrequtils`, que não existe no Debian 13.
2. Use um cartão de 16 GB ou mais (classe A1/U3, de preferência).
3. Grave a imagem (troque `/dev/sdX` pelo cartão e confira com `lsblk` antes):
   ```bash
   xzcat <imagem>.img.xz | sudo dd of=/dev/sdX bs=4M status=progress conv=fsync
   ```
   Ou use o balenaEtcher.

## 3. Primeiro boot

1. Coloque o cartão na placa, ligue o **cabo de rede** no roteador e use uma fonte USB-C de 5 V / 2 A ou mais.
2. Descubra o IP da placa no roteador e entre por SSH: `ssh orangepi@<ip-da-placa>` (na imagem oficial, a senha padrão é `orangepi`; troque com `passwd`).

## 4. Copiar o pacote e preparar a placa (do PC)

```bash
scp edge_pacote.tar.gz orangepi@<ip-da-placa>:~
ssh -t orangepi@<ip-da-placa> 'tar xzf edge_pacote.tar.gz && bash edge_pacote/setup_pi.sh'
```

O `-t` é necessário porque o setup chama `sudo`, que pede a senha num terminal. O setup leva de 10 a 20 minutos e:

- instala Python, ONNX Runtime, NCNN e OpenCV num ambiente virtual (`~/sar-venv`);
- liga o chrony (relógio sincronizado);
- fixa o governor da CPU em `performance` (clock fixo no máximo);
- cria 1 GB de swap.

No fim ele imprime `OK onnxruntime ... | ncnn ...` e o governor. Se o governor não for `performance`, fixe antes do benchmark (vale até reiniciar):

```bash
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```

## 5. Rodar o benchmark (na placa)

1. Teste rápido (alguns minutos):
   ```bash
   cd ~/edge_pacote && N=30 REPS=1 bash rodar_bench_pi.sh
   ```
2. Execução completa (algumas horas; o `nohup` mantém o processo se o SSH cair). Acompanhe com `tail -f ~/edge_pacote/bench.log`:
   ```bash
   cd ~/edge_pacote && nohup bash rodar_bench_pi.sh > bench.log 2>&1 &
   ```
3. Série × pipeline em paralelo: `bash rodar_pipeline_pi.sh`.
4. Nuvem, chamada a partir da placa: `bash rodar_bench_nuvem.sh https://<usuario>-<space>.hf.space "cabo"`.
5. Copie os resultados de volta para o PC:
   ```bash
   scp orangepi@<ip-da-placa>:~/edge_pacote/resultados/*.csv results/
   ```

## Cuidados

- Use dissipador e, se possível, ventilação: o processador (H618) reduz o clock quando esquenta. O `bench.py` grava a temperatura, então confira se não houve limitação térmica.
- O `m` 640 em FP32 usa ~0,5 GB de RAM; o script o roda por último.
