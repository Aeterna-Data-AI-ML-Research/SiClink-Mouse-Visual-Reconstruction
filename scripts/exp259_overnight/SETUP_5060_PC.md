# Using the Windows 11 PC with the RTX 5060 for SiClink training

About 15 minutes. You do steps 1 to 5. Claude does step 6 after you say it is ready. Only do this on your home network, and only on a PC that belongs to you.

## 1. Check the graphics card (on the PC)

Open PowerShell and run:

```powershell
nvidia-smi
```

It should show the RTX 5060, about 8 GB (8,000 MiB or a little more) and "CUDA Version" 12.8 or higher. If the number is lower or the command is missing, install the current driver from nvidia.com first.

## 2. Make a separate Windows user (on the PC)

A normal user without administrator rights. The training then cannot change your system or read your own files.

Open PowerShell **as administrator**:

```powershell
net user siclink * /add
```

It asks for a password. Choose one and keep it to yourself. It is needed only in step 4, and you type it, not Claude.

## 3. Switch on remote login (on the PC, same window)

```powershell
Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0
Start-Service sshd
Set-Service -Name sshd -StartupType Automatic
```

* Settings > Network & internet > your connection > Network profile type: **Private network**.
* Settings > System > Power: never sleep while plugged in.
* Do not open port 22 in your router. The PC only has to be reachable from this Mac.

Find the PC's address (the line "IPv4 Address", for example 192.168.1.50):

```powershell
ipconfig
```

## 4. Make a key and copy it (on this Mac, in Terminal)

Replace `192.168.1.50` by the address from step 3. The second and third command ask for the password from step 2.

```bash
ssh-keygen -t ed25519 -N "" -C siclink-training -f ~/.ssh/siclink_pc
```

```bash
ssh siclink@192.168.1.50 mkdir .ssh
```

```bash
scp ~/.ssh/siclink_pc.pub siclink@192.168.1.50:.ssh/authorized_keys
```

## 5. Test it (on this Mac)

This must answer without asking for a password:

```bash
ssh -i ~/.ssh/siclink_pc siclink@192.168.1.50 nvidia-smi
```

Then tell Claude the address and that the test worked. Never send the password.

## 6. What Claude does then

1. Install Python and PyTorch for CUDA 12.8 in the `siclink` user (about 10 GB).
2. Copy the training code and about 1 GB of intermediate files. Not needed there: Kaggle login, submissions, notebooks.
3. Train one network that already exists on the Mac (`c0`, mouse 2) and compare time and score. The PC is used only if the score matches.
4. Then run tests for mouse 2, Task 3, in parallel with the Mac.

## To undo everything

PowerShell as administrator on the PC:

```powershell
Stop-Service sshd
Set-Service -Name sshd -StartupType Disabled
net user siclink /delete
```

The folder `C:\Users\siclink` can then be deleted. The competition data must not stay on a PC that you give away.
