(() => {
  "use strict";
  const root = document.documentElement;
  const repository = "https://github.com/w1767178707/XiyiML";
  const version = root.querySelector('meta[name="version"]').content;
  const prefix = `xiyiml-${version}`;
  const win = `${prefix}-windows-x86_64`;
  const linux = `${prefix}-linux-x86_64`;
  const deb = `xiyiml_${version.replace("-", ".")}-1_amd64.deb`;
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
    prompt: ["安装 Rust 和系统链接器。解压源码 ZIP，在含 Cargo.toml 的根目录运行。", "Install Rust and a system linker. Extract the source ZIP and run these commands beside its Cargo.toml."],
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
    const cli = route === "source" ? cargo : os === "windows" ? power : route === "portable" ? shell : "xiyiml ";
    select("#project-commands").textContent = cli + "new my-model\ncd my-model\ncargo run --offline";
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
  const menu = select("#menu");
  const nav = select("#navigation");
  menu.hidden = false;
  const setOpen = open => {
    menu.setAttribute("aria-expanded", String(open));
    nav.classList.toggle("is-open", open);
  };
  menu.addEventListener("click", () => {
    const open = !nav.classList.contains("is-open");
    setOpen(open);
    if (open) nav.querySelector("a").focus({ preventScroll: true });
  });
  document.addEventListener("focusin", event => {
    if (!nav.contains(event.target) && event.target !== menu) setOpen(false);
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && nav.classList.contains("is-open")) {
      setOpen(false);
      menu.focus();
    }
  });
  document.addEventListener("click", event => {
    if (!menu.contains(event.target)) setOpen(false);
  });
  const reveal = () => {
    const target = document.getElementById(location.hash.slice(1));
    if (target?.classList.contains("experiment")) target.open = true;
  };
  window.addEventListener("hashchange", reveal);
  for (const link of document.querySelectorAll('a[href^="#run-"]')) {
    link.addEventListener("click", () => { document.querySelector(link.hash).open = true; });
  }
  reveal();
  const tasks = select(".vision-tasks");
  const weight = select("#yolo-weight");
  tasks.hidden = false;
  for (const button of tasks.querySelectorAll("button")) {
    button.addEventListener("click", () => {
      const { task, weight: filename } = button.dataset;
      for (const option of tasks.querySelectorAll("button")) {
        const active = option === button;
        option.setAttribute("aria-pressed", String(active));
        select("#yolo-" + option.dataset.task).hidden = !active;
      }
      weight.href = new URL(filename, weight.href).href;
      weight.textContent = filename;
      for (const prefix of document.querySelectorAll(".yolo-task")) prefix.textContent = task === "detect" ? "" : task + " ";
      for (const output of document.querySelectorAll(".yolo-output")) output.textContent = task;
    });
  }
  for (const button of document.querySelectorAll(".copy")) {
    const block = button.closest(".command-pane, .recipe");
    const code = block.querySelector("code");
    const caption = button.querySelector("span");
    const prompt = caption.textContent;
    let timer;
    button.hidden = false;
    button.addEventListener("click", async () => {
      let copied = false;
      try {
        await navigator.clipboard.writeText(code.textContent);
        copied = true;
      } catch {
        const selection = window.getSelection();
        const range = document.createRange();
        range.selectNodeContents(code);
        selection.removeAllRanges();
        selection.addRange(range);
        try { copied = document.execCommand("copy"); } catch {}
      }
      const message = copied ? pick(["已复制", "Copied"]) : pick(["请手动复制", "Copy manually"]);
      select("#copy-status").textContent = message;
      caption.textContent = message;
      clearTimeout(timer);
      timer = setTimeout(() => { caption.textContent = prompt; }, 2600);
    });
  }
  showRecipe();
})();
