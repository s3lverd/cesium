fn main() {
    println!("cargo:rerun-if-changed=app.manifest");
    println!("cargo:rerun-if-changed=../icons/icon.ico");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = tauri_winres::WindowsResource::new();
        res.set_icon("../icons/icon.ico");
        res.set_manifest_file("app.manifest");
        res.set("ProductName", "Remove Cesium");
        res.set("FileDescription", "Remove Cesium cleanup tool");
        res.set("LegalCopyright", "GPL-3.0-or-later");
        if let Err(e) = res.compile() {
            panic!("failed to compile Windows resources for remove-cesium: {e}");
        }
    }
}
