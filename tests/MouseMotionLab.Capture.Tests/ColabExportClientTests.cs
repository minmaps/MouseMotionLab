using MouseMotionLab.Capture.Services;

namespace MouseMotionLab.Capture.Tests;

public sealed class ColabExportClientTests
{
    [Fact]
    public void ParseResultExtractsNotebookAndBundlePaths()
    {
        const string json = """
            {
              "notebook": "C:\\repo\\notebooks\\MouseMotionLab-GPU.ipynb",
              "bundle": "C:\\repo\\artifacts\\colab-export\\mousemotion-colab-bundle.zip"
            }
            """;

        var result = ColabExportClient.ParseResult(json);

        Assert.Equal(@"C:\repo\notebooks\MouseMotionLab-GPU.ipynb", result.NotebookPath);
        Assert.Equal(@"C:\repo\artifacts\colab-export\mousemotion-colab-bundle.zip", result.BundlePath);
    }

    [Theory]
    [InlineData("")]
    [InlineData("{}")]
    [InlineData("""{"notebook":"a.ipynb"}""")]
    public void ParseResultRejectsEmptyOrIncompletePayload(string payload)
    {
        Assert.Throws<InvalidDataException>(() => ColabExportClient.ParseResult(payload));
    }
}
