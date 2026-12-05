(() => {
  "use strict";
  const root = document.documentElement;
  const repository = "https://github.com/w1767178707/XiyiML";
  const version = "0.1.1-alpha";
  const prefix = `xiyiml-${version}`;
  const win = `${prefix}-windows-x86_64`;
  const linux = `${prefix}-linux-x86_64`;
  const deb = "xiyiml_0.1.1.alpha-1_amd64.deb";
  const source = `${prefix}-source.zip`;
  const power = '& $xiyi ';
  const shell = '"$xiyi" ';
  const cargo = 'cargo run --release --locked --offline --manifest-path cli/Cargo.toml -- ';
  const demo = (run) => ["demo train demo.safetensors", "inspect demo.safetensors", "demo predict demo.safetensors"].map(command => run + command);
  const build = {
    install: {
      windows: {
        file: win + ".msi", label: ["下载 MSI", "Download MSI"],
        prompt: ["下载并双击 MSI。安装完成后，在可写目录打开 PowerShell。", "Download and open the MSI. After installation, open PowerShell in a writable directory."],
        commands: ['$xiyi = "$env:LOCALAPPDATA\\Programs\\XiyiML\\xiyiml.exe"', ...demo(power)]
      },
      linux: {
        file: deb, label: ["下载 DEB", "Download DEB"],
        prompt: ["在 Ubuntu 或 Debian 的下载目录打开终端，安装并运行示例。", "Open a terminal in your download directory on Ubuntu or Debian, then install and run the demo."],
        commands: [`sudo apt install ./${deb}`, ...demo("xiyiml ")]
      }
    },
    portable: {
      windows: {
        file: win + "-portable.zip", label: ["下载便携 ZIP", "Download portable ZIP"],
        prompt: ["下载 Windows 便携包，在下载目录打开 PowerShell。", "Download the Windows portable archive and open PowerShell in your download directory."],
        commands: [`Expand-Archive .\\${win}-portable.zip -DestinationPath .\\xiyiml-portable`, '$xiyi = (Resolve-Path .\\xiyiml-portable\\xiyiml.exe).Path', ...demo(power)]
      },
      linux: {
        file: linux + ".tar.gz", label: ["下载 tar.gz", "Download tar.gz"],
        prompt: ["在下载目录解压静态可执行文件，然后训练并加载权重。", "Extract the static executable in your download directory, then train and reload weights."],
        commands: [`tar -xzf ${linux}.tar.gz`, `xiyi="$PWD/${linux}/xiyiml"`, ...demo(shell)]
      }
    }
  };
  const sourceRecipe = {
    file: source, label: ["下载源码 ZIP", "Download source ZIP"],
    prompt: ["安装 Rust 1.100.1 和系统链接器。解压源码 ZIP，在含 Cargo.toml 的根目录运行。", "Install Rust 1.100.1 and a system linker. Extract the source ZIP and run these commands beside its Cargo.toml."],
    commands: demo(cargo)
  };
  const select = selector => document.querySelector(selector);
  const routeButtons = [...document.querySelectorAll("[data-route]")];
  const osButtons = [...document.querySelectorAll("[data-os]")];
  const english = root.lang === "en";
  if (!english && new URLSearchParams(location.search).get("lang") === "en") {
    location.replace(select("#language").href + location.hash);
    return;
  }
  let route = "install";
  let os = /Linux/i.test(navigator.platform) && !/Android/i.test(navigator.userAgent) ? "linux" : "windows";
  const pick = text => text[english ? 1 : 0];

  function showRecipe() {
    const recipe = route === "source" ? sourceRecipe : build[route][os];
    select("#instructions").textContent = pick(recipe.prompt);
    select("#commands").textContent = recipe.commands.join("\n");
    const file = select("#route-file");
    file.textContent = pick(recipe.label);
    file.href = repository + "/releases/download/v" + version + "/" + recipe.file;
    select(".os-picker").hidden = route === "source";
    for (const button of routeButtons) {
      const active = button.dataset.route === route;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", String(active));
    }
    for (const button of osButtons) button.setAttribute("aria-pressed", String(button.dataset.os === os));
    select("#copy-status").textContent = "";
    select("#copy span").textContent = pick(["复制", "Copy"]);
  }
  for (const button of routeButtons) button.addEventListener("click", () => { route = button.dataset.route; showRecipe(); });
  for (const button of osButtons) button.addEventListener("click", () => { os = button.dataset.os; showRecipe(); });
  const language = select("#language");
  language.addEventListener("click", () => { language.hash = location.hash; });
  select("#copy").addEventListener("click", async () => {
    let copied = false;
    try {
      await navigator.clipboard.writeText(select("#commands").textContent);
      copied = true;
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(select("#commands"));
      selection.removeAllRanges();
      selection.addRange(range);
      try { copied = document.execCommand("copy"); } catch { /* Selection remains available for manual copy. */ }
    }
    const message = copied ? pick(["已复制", "Copied"]) : pick(["已选中命令，请手动复制", "Commands selected. Copy manually."]);
    select("#copy-status").textContent = message;
    select("#copy span").textContent = message;
  });
  select("#copy").hidden = false;
  showRecipe();
})();
