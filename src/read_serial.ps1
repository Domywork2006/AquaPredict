param(
    [Parameter(Mandatory = $true)][string]$Port,
    [int]$Baud = 115200
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$serialPort = [System.IO.Ports.SerialPort]::new($Port, $Baud, 'None', 8, 'One')
$serialPort.NewLine = "`n"
$serialPort.ReadTimeout = 1000
try {
    $serialPort.Open()
    while ($true) {
        try {
            $line = $serialPort.ReadLine()
            [Console]::WriteLine($line.Trim())
        } catch [System.TimeoutException] {
            continue
        }
    }
} finally {
    $serialPort.Dispose()
}
