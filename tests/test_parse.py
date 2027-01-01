from support_rag.parse import split_headings, strip_jsx

MDX = """\
import Foo from 'bar'

Intro line.

<Tabs
  scrollable
  size="large"
>
<TabPanel id="js" label="JavaScript">

## Install

Run this:

```bash
# not a heading
npm i <Package>
```

### Configure

Set the key.

#### Deep detail

Still in Configure.
</TabPanel>
</Tabs>

<$CodeSample
path="/x/index.ts"
language="ts"
/>

## Usage

Call it.
"""


def test_strip_and_split():
    body = strip_jsx(MDX)
    assert "<Tabs" not in body and "TabPanel" not in body and "CodeSample" not in body
    assert "import Foo" not in body
    assert "npm i <Package>" in body  # code blocks are left untouched

    intro, sections = split_headings(body)
    assert intro == "Intro line."
    assert [s.heading for s in sections] == ["Install", "Usage"]
    install = sections[0]
    assert "# not a heading" in install.text  # comment inside code did not become a heading
    assert [s.heading for s in install.subsections] == ["Configure"]
    assert "#### Deep detail" in install.subsections[0].text
    assert "Still in Configure." in install.subsections[0].text
    assert sections[1].text == "Call it."
