#!/usr/bin/env python3
"""
Execute notebook and export to multiple formats for web presentation.
"""
import sys
from pathlib import Path
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
from nbconvert import HTMLExporter, MarkdownExporter

def main():
    notebook_path = Path("notebooks/ablation_study.ipynb")
    outputs_dir = Path("outputs")

    if not notebook_path.exists():
        print(f"Error: Notebook not found at {notebook_path}")
        sys.exit(1)

    outputs_dir.mkdir(exist_ok=True)

    print("=" * 80)
    print("EXECUTING NOTEBOOK AND EXPORTING")
    print("=" * 80)

    # Load notebook
    print(f"\nLoading notebook: {notebook_path}")
    with open(notebook_path, 'r') as f:
        nb = nbformat.read(f, as_version=4)

    # Execute notebook
    print("\n[1/3] Executing notebook...")
    print("This may take several minutes...")
    try:
        ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
        ep.preprocess(nb, {'metadata': {'path': 'notebooks/'}})

        # Save executed notebook
        with open(notebook_path, 'w') as f:
            nbformat.write(nb, f)
        print(f"✓ Notebook executed and saved with outputs: {notebook_path}")
    except Exception as e:
        print(f"✗ Failed to execute notebook: {e}")
        sys.exit(1)

    # Convert to HTML
    print("\n[2/3] Converting to HTML...")
    html_output = outputs_dir / "ablation_study.html"
    try:
        html_exporter = HTMLExporter()
        html_exporter.template_name = 'classic'
        (body, resources) = html_exporter.from_notebook_node(nb)

        with open(html_output, 'w') as f:
            f.write(body)
        print(f"✓ HTML exported to: {html_output}")
    except Exception as e:
        print(f"✗ Failed to convert to HTML: {e}")

    # Convert to markdown
    print("\n[3/3] Converting to Markdown...")
    md_output = outputs_dir / "ablation_study.md"
    try:
        md_exporter = MarkdownExporter()
        (body, resources) = md_exporter.from_notebook_node(nb)

        with open(md_output, 'w') as f:
            f.write(body)

        # Also save embedded images
        if 'outputs' in resources:
            for filename, data in resources['outputs'].items():
                image_path = outputs_dir / filename
                with open(image_path, 'wb') as f:
                    f.write(data)

        print(f"✓ Markdown exported to: {md_output}")
    except Exception as e:
        print(f"✗ Failed to convert to Markdown: {e}")

    print("\n" + "=" * 80)
    print("EXPORT COMPLETE")
    print("=" * 80)
    print("\nGenerated files:")
    print(f"  • {notebook_path} (executed with outputs)")
    print(f"  • {html_output} (web-viewable HTML)")
    print(f"  • {md_output} (Markdown for GitHub/docs)")
    print("\nYou can:")
    print("  - Open HTML in browser: open outputs/ablation_study.html")
    print("  - View notebook on GitHub (it will render with outputs)")
    print("  - Upload to nbviewer.org: https://nbviewer.org/")
    print("  - Host on GitHub Pages")
    print("  - Share via Google Colab")

if __name__ == "__main__":
    main()