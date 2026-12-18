"""Read-only Windows GPU diagnostics (prints; changes nothing).  Run via:  exam.py --diag"""
import subprocess, sys


def ps(cmd, limit=6000):
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=120)
        return (r.stdout + r.stderr).strip()[:limit]
    except Exception as e:
        return f"(failed: {e})"


def main():
    sections = [
        ("machine", "Get-CimInstance Win32_ComputerSystem | Select Manufacturer,Model | fl; Get-CimInstance Win32_BIOS | Select SMBIOSBIOSVersion,ReleaseDate | fl; Get-CimInstance Win32_Processor | Select Name,NumberOfCores,NumberOfLogicalProcessors | fl; (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB"),
        ("video controllers (present)", "Get-CimInstance Win32_VideoController | Select Name,DriverVersion,Status,PNPDeviceID | fl"),
        ("display + NVIDIA devices incl. phantom", "Get-PnpDevice | ? { $_.Class -eq 'Display' -or $_.FriendlyName -match 'NVIDIA|GeForce' } | Select FriendlyName,Class,Status,Problem,Present,InstanceId | ft -AutoSize -Wrap | Out-String -Width 220"),
        ("PCI devices PRESENT on the bus (is anything with VEN_10DE / 3D or VGA controller there?)", "Get-PnpDevice -PresentOnly | ? { $_.InstanceId -like 'PCI\\*' } | Select FriendlyName,Class,Status,InstanceId | ft -AutoSize -Wrap | Out-String -Width 220"),
        ("PCI devices with problems", "Get-PnpDevice -PresentOnly | ? { $_.InstanceId -like 'PCI\\*' -and $_.Status -ne 'OK' } | Select FriendlyName,Class,Status,Problem,InstanceId | ft -AutoSize -Wrap | Out-String -Width 220"),
        ("NVIDIA drivers in the driver store", "pnputil /enum-drivers | Select-String -Context 0,6 -Pattern 'nv|NVIDIA' | Select -First 60 | Out-String"),
        ("nvidia-smi", "nvidia-smi 2>&1 | Out-String"),
        ("NVIDIA services", "Get-Service | ? { $_.Name -match 'nv|NVIDIA' } | Select Name,Status,StartType | ft -AutoSize | Out-String"),
        ("recent display/NVIDIA warnings+errors (System log)", "Get-WinEvent -FilterHashtable @{LogName='System'; Level=1,2,3; StartTime=(Get-Date).AddDays(-7)} -MaxEvents 400 -ErrorAction SilentlyContinue | ? { $_.ProviderName -match 'nvlddmkm|Display|NVIDIA|dxgkrnl|PCI|ACPI|Kernel-PnP' } | Select -First 25 TimeCreated,ProviderName,Id,@{n='Msg';e={($_.Message -split \"`n\")[0]}} | ft -AutoSize -Wrap | Out-String -Width 220"),
        ("power/boot", "powercfg /a | Out-String; (Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Power' -ErrorAction SilentlyContinue).HiberbootEnabled"),
        ("hybrid-graphics hints (apps that switch GPU mode)", "Get-ChildItem 'C:\\Program Files','C:\\Program Files (x86)' -Directory -ErrorAction SilentlyContinue | ? { $_.Name -match 'ASUS|Armoury|Lenovo|Legion|Acer|Nitro|MSI|Dragon|Omen|HP|Dell|Alienware|GIGABYTE|Razer|NVIDIA' } | Select -ExpandProperty Name | Out-String"),
    ]
    for title, cmd in sections:
        print(f"\n===== {title} =====", flush=True)
        print(ps(cmd), flush=True)


if __name__ == "__main__":
    main()
