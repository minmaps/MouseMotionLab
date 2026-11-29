using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace MouseMotionLab.Capture.Services;

public sealed record ColabExportResult(
    [property: JsonPropertyName("notebook")] string NotebookPath,
    [property: JsonPropertyName("bundle")] string BundlePath)
{
    public long BundleSizeBytes => File.Exists(BundlePath) ? new FileInfo(BundlePath).Length : 0L;
}

public sealed class ColabExportClient
{
    private readonly string _repositoryRoot;
    private readonly string _pythonExecutable;

    public ColabExportClient(string repositoryRoot)
    {
        _repositoryRoot = Path.GetFullPath(repositoryRoot);
        var virtualEnvironmentPython = Path.Combine(_repositoryRoot, ".venv", "Scripts", "python.exe");
        _pythonExecutable = File.Exists(virtualEnvironmentPython) ? virtualEnvironmentPython : "python";
    }

    public async Task<ColabExportResult> ExportAsync(
        string? databasePath = null,
        string? outputDirectory = null,
        CancellationToken cancellationToken = default)
    {
        var scriptPath = Path.Combine(_repositoryRoot, "scripts", "export_colab.py");
        if (!File.Exists(scriptPath))
        {
            throw new FileNotFoundException("Le script scripts/export_colab.py est introuvable.", scriptPath);
        }

        var resolvedDatabase = string.IsNullOrWhiteSpace(databasePath)
            ? Path.Combine(_repositoryRoot, "data", "mousemotion.db")
            : Path.GetFullPath(databasePath);
        if (!File.Exists(resolvedDatabase))
        {
            throw new FileNotFoundException("La base SQLite des captures est introuvable.", resolvedDatabase);
        }

        var resolvedOutput = string.IsNullOrWhiteSpace(outputDirectory)
            ? Path.Combine(_repositoryRoot, "artifacts", "colab-export")
            : Path.GetFullPath(outputDirectory);

        var startInfo = new ProcessStartInfo
        {
            FileName = _pythonExecutable,
            WorkingDirectory = _repositoryRoot,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };
        startInfo.ArgumentList.Add(scriptPath);
        startInfo.ArgumentList.Add("--database");
        startInfo.ArgumentList.Add(resolvedDatabase);
        startInfo.ArgumentList.Add("--output");
        startInfo.ArgumentList.Add(resolvedOutput);

        using var process = new Process { StartInfo = startInfo };
        if (!process.Start())
        {
            throw new InvalidOperationException("Impossible de lancer le script Python d’export Colab.");
        }

        var outputTask = process.StandardOutput.ReadToEndAsync(cancellationToken);
        var errorTask = process.StandardError.ReadToEndAsync(cancellationToken);
        await process.WaitForExitAsync(cancellationToken).ConfigureAwait(false);
        var output = await outputTask.ConfigureAwait(false);
        var error = await errorTask.ConfigureAwait(false);
        if (process.ExitCode != 0)
        {
            throw new InvalidOperationException(
                $"L’export Colab a échoué (code {process.ExitCode}) : {error.Trim()}");
        }

        var result = ParseResult(output);
        if (!File.Exists(result.BundlePath))
        {
            throw new FileNotFoundException("L’archive ZIP Colab attendue n’a pas été générée.", result.BundlePath);
        }

        return result;
    }

    public static ColabExportResult ParseResult(string json)
    {
        if (string.IsNullOrWhiteSpace(json))
        {
            throw new InvalidDataException("Le script d’export Colab n’a retourné aucune sortie JSON.");
        }

        var result = JsonSerializer.Deserialize<ColabExportResult>(json);
        if (result is null ||
            string.IsNullOrWhiteSpace(result.NotebookPath) ||
            string.IsNullOrWhiteSpace(result.BundlePath))
        {
            throw new InvalidDataException("La sortie JSON de l’export Colab est incomplète.");
        }

        return result;
    }
}
