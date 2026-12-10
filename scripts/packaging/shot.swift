import Cocoa
import WebKit

// usage: shot <html> <out.png> <width> <height> <wait_seconds> [js_to_eval_before_snapshot]
final class H: NSObject, WKScriptMessageHandler, WKNavigationDelegate {
    var web: WKWebView!
    var out = ""
    var wait = 2.0
    var js = ""
    func userContentController(_ c: WKUserContentController, didReceive m: WKScriptMessage) {
        print("JS:", m.body)
    }
    func webView(_ w: WKWebView, didFinish n: WKNavigation!) {
        DispatchQueue.main.asyncAfter(deadline: .now() + wait) {
            let go: () -> Void = {
                let cfg = WKSnapshotConfiguration()
                self.web.takeSnapshot(with: cfg) { img, err in
                    if let img = img, let tiff = img.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff),
                       let png = rep.representation(using: .png, properties: [:]) {
                        try? png.write(to: URL(fileURLWithPath: self.out))
                        print("saved", self.out)
                    } else { print("snapshot failed", String(describing: err)) }
                    NSApp.terminate(nil)
                }
            }
            if self.js.isEmpty { go() } else {
                self.web.evaluateJavaScript(self.js) { r, e in
                    print("eval:", String(describing: r), String(describing: e))
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) { go() }
                }
            }
        }
    }
}

let a = CommandLine.arguments
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let h = H()
h.out = a[2]
h.wait = Double(a[5]) ?? 2
if a.count > 6 { h.js = a[6] }
let cfg = WKWebViewConfiguration()
let ucc = WKUserContentController()
ucc.add(h, name: "err")
let boot = "window.addEventListener('error',function(e){webkit.messageHandlers.err.postMessage('ERR '+e.message+' @'+e.lineno)});" +
  "var _l=console.log;console.log=function(){webkit.messageHandlers.err.postMessage('LOG '+Array.prototype.join.call(arguments,' '))};"
ucc.addUserScript(WKUserScript(source: boot, injectionTime: .atDocumentStart, forMainFrameOnly: true))
cfg.userContentController = ucc
let w = CGFloat(Double(a[3]) ?? 1280), hh = CGFloat(Double(a[4]) ?? 800)
let web = WKWebView(frame: NSRect(x: 0, y: 0, width: w, height: hh), configuration: cfg)
web.navigationDelegate = h
h.web = web
let win = NSWindow(contentRect: NSRect(x: 0, y: 0, width: w, height: hh), styleMask: [.titled], backing: .buffered, defer: false)
win.contentView = web
win.orderBack(nil)
let url = URL(fileURLWithPath: a[1])
web.loadFileURL(url, allowingReadAccessTo: url.deletingLastPathComponent())
app.run()
