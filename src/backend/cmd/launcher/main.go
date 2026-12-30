//go:build windows

package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"unsafe"
)

func messageBox(title, text string) {
	u32 := syscall.NewLazyDLL("user32.dll")
	mb := u32.NewProc("MessageBoxW")
	t, _ := syscall.UTF16PtrFromString(title)
	m, _ := syscall.UTF16PtrFromString(text)
	_, _, _ = mb.Call(0, uintptr(unsafe.Pointer(m)), uintptr(unsafe.Pointer(t)), 0x10)
}

func main() {
	exe, err := os.Executable()
	if err != nil {
		messageBox("MamboTTS Live", fmt.Sprintf("无法获取启动器路径：%v", err))
		os.Exit(1)
	}
	rootDir := filepath.Dir(exe)
	appDir := filepath.Join(rootDir, "app")
	target := filepath.Join(appDir, "MamboTTS.exe")

	if _, err := os.Stat(target); err != nil {
		messageBox("MamboTTS Live", fmt.Sprintf("未找到主程序：\n%s\n\n请确认已完整解压压缩包（保留 app 目录）。", target))
		os.Exit(1)
	}

	cmd := exec.Command(target, os.Args[1:]...)
	cmd.Dir = appDir
	if err := cmd.Start(); err != nil {
		messageBox("MamboTTS Live", fmt.Sprintf("启动失败：%v", err))
		os.Exit(1)
	}
}
