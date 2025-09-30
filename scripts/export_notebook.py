#!/usr/bin/env python3
"""
Export existing notebook (with outputs) to HTML and Markdown for web presentation.
Does NOT re-execute the notebook - just converts existing outputs.
"""
import sys
from pathlib import Path
import nbformat
from nbconvert import HTMLExporter, MarkdownExporter

def main():
    notebook_path = Path("notebooks/ablation_study.ipynb")
    outputs_dir = Path("outputs")

    if not notebook_path.exists():
        print(f"Error: Notebook not found at {notebook_path}")
        sys.exit(1)

    outputs_dir.mkdir(exist_ok=True)

    print("=" * 80)
    print("EXPORTING NOTEBOOK TO WEB FORMATS")
    print("=" * 80)

    # Load notebook (with existing outputs)
    print(f"\nLoading notebook: {notebook_path}")
    with open(notebook_path, 'r') as f:
        nb = nbformat.read(f, as_version=4)

    print(f"Notebook has {len(nb.cells)} cells")

    # Convert to HTML
    print("\n[1/2] Converting to HTML...")
    html_output = outputs_dir / "ablation_study.html"
    try:
        html_exporter = HTMLExporter()
        html_exporter.template_name = 'classic'
        (body, resources) = html_exporter.from_notebook_node(nb)

        with open(html_output, 'w') as f:
            f.write(body)
        print(f"✓ HTML exported to: {html_output}")
        print(f"  File size: {html_output.stat().st_size / 1024 / 1024:.2f} MB")
    except Exception as e:
        print(f"✗ Failed to convert to HTML: {e}")
        import traceback
        traceback.print_exc()

    # Convert to markdown
    print("\n[2/2] Converting to Markdown...")
    md_output = outputs_dir / "ablation_study.md"
    try:
        md_exporter = MarkdownExporter()
        (body, resources) = md_exporter.from_notebook_node(nb)

        with open(md_output, 'w') as f:
            f.write(body)

        # Also save embedded images
        if 'outputs' in resources:
            print(f"  Saving {len(resources['outputs'])} embedded images...")
            for filename, data in resources['outputs'].items():
                image_path = outputs_dir / filename
                with open(image_path, 'wb') as f:
                    f.write(data)
                print(f"    - {filename}")

        print(f"✓ Markdown exported to: {md_output}")
        print(f"  File size: {md_output.stat().st_size / 1024:.2f} KB")
    except Exception as e:
        print(f"✗ Failed to convert to Markdown: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 80)
    print("EXPORT COMPLETE")
    print("=" * 80)
    print("\nGenerated files:")
    print(f"  • {html_output} (web-viewable HTML)")
    print(f"  • {md_output} (Markdown for GitHub/docs)")
    print("\nYou can:")
    print(f"  - Open HTML in browser: open {html_output}")
    print("  - View notebook on GitHub (it will render with outputs)")
    print("  - Upload to nbviewer.org: https://nbviewer.org/")
    print("  - Host on GitHub Pages")

if __name__ == "__main__":
    main()