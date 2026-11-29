using System.IO;
using System.Text.Json;

namespace MouseMotionLab.Capture.Services;

public sealed class SelectedDeviceStore
{
    private readonly string _filePath;

    public SelectedDeviceStore(string? filePath = null)
    {
        _filePath = Path.GetFullPath(filePath ?? Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "MouseMotionLab",
            "selected-device.json"));
    }

    public string? Load()
    {
        try
        {
            var payload = JsonSerializer.Deserialize<StoredDevice>(File.ReadAllText(_filePath));
            return string.IsNullOrWhiteSpace(payload?.DeviceId) ? null : payload.DeviceId;
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or JsonException)
        {
            return null;
        }
    }

    public void Save(string deviceId)
    {
        if (string.IsNullOrWhiteSpace(deviceId))
        {
            return;
        }

        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(_filePath)!);
            var temporaryPath = $"{_filePath}.{Guid.NewGuid():N}.tmp";
            try
            {
                File.WriteAllText(temporaryPath, JsonSerializer.Serialize(new StoredDevice(deviceId)));
                File.Move(temporaryPath, _filePath, overwrite: true);
            }
            finally
            {
                if (File.Exists(temporaryPath))
                {
                    File.Delete(temporaryPath);
                }
            }
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            // Non-fatal preference persistence error.
        }
    }

    private sealed record StoredDevice(string DeviceId);
}
