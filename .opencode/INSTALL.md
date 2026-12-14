# Use RigorML in OpenCode

Clone RigorML and link its plugin and skills into the OpenCode configuration directory.

```bash
git clone https://github.com/moti4k/RigorML.git rigorml
rigorml_root="$(pwd)/rigorml"
opencode_dir="${OPENCODE_CONFIG_DIR:-$HOME/.config/opencode}"
mkdir -p "$opencode_dir/plugins" "$opencode_dir/skills"
ln -s "$rigorml_root/.opencode/plugins/rigorml.js" "$opencode_dir/plugins/rigorml.js"
ln -s "$rigorml_root/skills" "$opencode_dir/skills/rigorml"
```

Restart OpenCode and ask it to review a competition solution using `ml-competition`.
