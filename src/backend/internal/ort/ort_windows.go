//go:build windows

package ort

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"unsafe"
)

const (
	OrtAPIVersion = 19

	// OrtLoggingLevel
	LogLevelVerbose = 0
	LogLevelInfo    = 1
	LogLevelWarning = 2
	LogLevelError   = 3
	LogLevelFatal   = 4

	// GraphOptimizationLevel
	GraphOptDisableAll = 0
	GraphOptBasic      = 1
	GraphOptExtended   = 2
	GraphOptEnableAll  = 99

	// ONNXTensorElementDataType
	TensorElementTypeFloat = 1
	TensorElementTypeInt64 = 7

	// OrtAllocatorType / OrtMemType
	OrtArenaAllocator = 0
	OrtMemTypeDefault = 0
)

// Exact 0-based function pointer slots in struct OrtApi (ORT v1.19.2, API v19).
const (
	slotGetErrorCode                         = 1
	slotGetErrorMessage                      = 2
	slotCreateEnv                            = 3
	slotCreateSession                        = 7
	slotRun                                  = 9
	slotCreateSessionOptions                 = 10
	slotSetSessionGraphOptimizationLevel     = 23
	slotSetIntraOpNumThreads                 = 24
	slotSetInterOpNumThreads                 = 25
	slotCreateRunOptions                     = 39
	slotRunOptionsSetTerminate               = 46
	slotRunOptionsUnsetTerminate             = 47
	slotCreateTensorWithDataAsOrtValue       = 49
	slotGetTensorMutableData                 = 51
	slotGetTensorElementType                 = 60
	slotGetDimensionsCount                   = 61
	slotGetDimensions                        = 62
	slotGetTensorShapeElementCount           = 64
	slotGetTensorTypeAndShape                = 65
	slotCreateMemoryInfo                     = 68
	slotCreateCpuMemoryInfo                  = 69
	slotAllocatorFree                        = 76
	slotGetAllocatorWithDefaultOptions       = 78
	slotReleaseEnv                           = 92
	slotReleaseStatus                        = 93
	slotReleaseMemoryInfo                    = 94
	slotReleaseSession                       = 95
	slotReleaseValue                         = 96
	slotReleaseRunOptions                    = 97
	slotReleaseTensorTypeAndShapeInfo        = 99
	slotReleaseSessionOptions                = 100
	slotGetAvailableProviders                = 125
	slotReleaseAvailableProviders            = 126
	slotRunWithBinding                       = 133
	slotCreateIoBinding                      = 134
	slotReleaseIoBinding                     = 135
	slotBindInput                            = 136
	slotBindOutput                           = 137
	slotBindOutputToDevice                   = 138
	slotGetBoundOutputValues                 = 140
	slotClearBoundInputs                     = 141
	slotClearBoundOutputs                    = 142
	slotSynchronizeBoundOutputs              = 203
	slotAppendExecutionProviderCUDA_V2       = 204
	slotCreateCUDAProviderOptions            = 205
	slotUpdateCUDAProviderOptions            = 206
	slotReleaseCUDAProviderOptions           = 208
)

var (
	kernel32        = syscall.NewLazyDLL("kernel32.dll")
	procSetDllDirW  = kernel32.NewProc("SetDllDirectoryW")
	procAddDllDir   = kernel32.NewProc("AddDllDirectory")
)

type ortApiBase struct {
	getApi           uintptr
	getVersionString uintptr
}

type API struct {
	dll     *syscall.DLL
	base    *ortApiBase
	slots   *[280]uintptr
	version string
}

// AddDllSearchDirs adds directories containing onnxruntime/CUDA DLLs to the Windows DLL search path.
func AddDllSearchDirs(dirs ...string) {
	pathVal := os.Getenv("PATH")
	var extras []string
	for _, d := range dirs {
		if d == "" {
			continue
		}
		if st, err := os.Stat(d); err == nil && st.IsDir() {
			extras = append(extras, d)
			if ptr, err := syscall.UTF16PtrFromString(d); err == nil {
				_, _, _ = procAddDllDir.Call(uintptr(unsafe.Pointer(ptr)))
			}
		}
	}
	if len(extras) > 0 {
		_ = os.Setenv("PATH", strings.Join(extras, ";")+";"+pathVal)
	}
}

func Load(dllPath string) (*API, error) {
	if dllPath == "" {
		dllPath = "onnxruntime.dll"
	} else {
		AddDllSearchDirs(filepath.Dir(dllPath))
	}
	dll, err := syscall.LoadDLL(dllPath)
	if err != nil {
		return nil, fmt.Errorf("load %s: %w", dllPath, err)
	}
	proc, err := dll.FindProc("OrtGetApiBase")
	if err != nil {
		return nil, fmt.Errorf("find OrtGetApiBase: %w", err)
	}
	basePtr, _, _ := proc.Call()
	if basePtr == 0 {
		return nil, errors.New("OrtGetApiBase returned NULL")
	}
	base := (*ortApiBase)(unsafe.Pointer(basePtr))
	verPtr, _, _ := syscall.SyscallN(base.getVersionString)
	ver := cstrToGo(verPtr)

	apiPtr, _, _ := syscall.SyscallN(base.getApi, uintptr(OrtAPIVersion))
	if apiPtr == 0 {
		return nil, fmt.Errorf("OrtApiBase.GetApi(%d) returned NULL (dll version=%s)", OrtAPIVersion, ver)
	}
	return &API{
		dll:     dll,
		base:    base,
		slots:   (*[280]uintptr)(unsafe.Pointer(apiPtr)),
		version: ver,
	}, nil
}

func (a *API) Version() string { return a.version }

func (a *API) call(slot int, args ...uintptr) uintptr {
	r, _, _ := syscall.SyscallN(a.slots[slot], args...)
	return r
}

func (a *API) checkStatus(status uintptr) error {
	if status == 0 {
		return nil
	}
	code := a.call(slotGetErrorCode, status)
	msgPtr := a.call(slotGetErrorMessage, status)
	msg := cstrToGo(msgPtr)
	a.call(slotReleaseStatus, status)
	return fmt.Errorf("ORT error (code=%d): %s", code, msg)
}

type Env struct {
	api *API
	ptr uintptr
}

func (a *API) CreateEnv(logLevel int, logID string) (*Env, error) {
	cLogID := append([]byte(logID), 0)
	var envPtr uintptr
	st := a.call(slotCreateEnv, uintptr(logLevel), uintptr(unsafe.Pointer(&cLogID[0])), uintptr(unsafe.Pointer(&envPtr)))
	runtime.KeepAlive(cLogID)
	if err := a.checkStatus(st); err != nil {
		return nil, err
	}
	return &Env{api: a, ptr: envPtr}, nil
}

func (e *Env) Close() {
	if e != nil && e.ptr != 0 {
		e.api.call(slotReleaseEnv, e.ptr)
		e.ptr = 0
	}
}

type MemoryInfo struct {
	api *API
	ptr uintptr
}

func (a *API) CreateCpuMemoryInfo() (*MemoryInfo, error) {
	var ptr uintptr
	st := a.call(slotCreateCpuMemoryInfo, uintptr(OrtArenaAllocator), uintptr(OrtMemTypeDefault), uintptr(unsafe.Pointer(&ptr)))
	if err := a.checkStatus(st); err != nil {
		return nil, err
	}
	return &MemoryInfo{api: a, ptr: ptr}, nil
}

func (a *API) CreateCudaMemoryInfo(deviceID int) (*MemoryInfo, error) {
	cName := append([]byte("Cuda"), 0)
	var ptr uintptr
	st := a.call(
		slotCreateMemoryInfo,
		uintptr(unsafe.Pointer(&cName[0])),
		uintptr(OrtArenaAllocator),
		uintptr(deviceID),
		uintptr(OrtMemTypeDefault),
		uintptr(unsafe.Pointer(&ptr)),
	)
	runtime.KeepAlive(cName)
	if err := a.checkStatus(st); err != nil {
		return nil, err
	}
	return &MemoryInfo{api: a, ptr: ptr}, nil
}

func (m *MemoryInfo) Close() {
	if m != nil && m.ptr != 0 {
		m.api.call(slotReleaseMemoryInfo, m.ptr)
		m.ptr = 0
	}
}

type SessionOptions struct {
	api *API
	ptr uintptr
}

func (a *API) CreateSessionOptions() (*SessionOptions, error) {
	var ptr uintptr
	st := a.call(slotCreateSessionOptions, uintptr(unsafe.Pointer(&ptr)))
	if err := a.checkStatus(st); err != nil {
		return nil, err
	}
	return &SessionOptions{api: a, ptr: ptr}, nil
}

func (o *SessionOptions) SetIntraOpNumThreads(n int) error {
	return o.api.checkStatus(o.api.call(slotSetIntraOpNumThreads, o.ptr, uintptr(n)))
}

func (o *SessionOptions) SetInterOpNumThreads(n int) error {
	return o.api.checkStatus(o.api.call(slotSetInterOpNumThreads, o.ptr, uintptr(n)))
}

func (o *SessionOptions) SetGraphOptimizationLevel(level int) error {
	return o.api.checkStatus(o.api.call(slotSetSessionGraphOptimizationLevel, o.ptr, uintptr(level)))
}

func (o *SessionOptions) AppendCUDA(deviceID int, arenaExtendStrategy string) error {
	var cudaOpts uintptr
	if err := o.api.checkStatus(o.api.call(slotCreateCUDAProviderOptions, uintptr(unsafe.Pointer(&cudaOpts)))); err != nil {
		return err
	}
	defer o.api.call(slotReleaseCUDAProviderOptions, cudaOpts)

	keys := []string{"device_id", "cudnn_conv_algo_search"}
	vals := []string{fmt.Sprintf("%d", deviceID), "HEURISTIC"}
	if arenaExtendStrategy != "" {
		keys = append(keys, "arena_extend_strategy")
		vals = append(vals, arenaExtendStrategy)
	}
	cKeys, kPtrs := cstrSlice(keys)
	cVals, vPtrs := cstrSlice(vals)
	st := o.api.call(slotUpdateCUDAProviderOptions, cudaOpts, uintptr(unsafe.Pointer(&kPtrs[0])), uintptr(unsafe.Pointer(&vPtrs[0])), uintptr(len(keys)))
	runtime.KeepAlive(cKeys)
	runtime.KeepAlive(cVals)
	runtime.KeepAlive(kPtrs)
	runtime.KeepAlive(vPtrs)
	if err := o.api.checkStatus(st); err != nil {
		return err
	}
	return o.api.checkStatus(o.api.call(slotAppendExecutionProviderCUDA_V2, o.ptr, cudaOpts))
}

func (o *SessionOptions) Close() {
	if o != nil && o.ptr != 0 {
		o.api.call(slotReleaseSessionOptions, o.ptr)
		o.ptr = 0
	}
}

type RunOptions struct {
	api *API
	ptr uintptr
}

func (a *API) CreateRunOptions() (*RunOptions, error) {
	var ptr uintptr
	if err := a.checkStatus(a.call(slotCreateRunOptions, uintptr(unsafe.Pointer(&ptr)))); err != nil {
		return nil, err
	}
	return &RunOptions{api: a, ptr: ptr}, nil
}

func (r *RunOptions) SetTerminate() error {
	return r.api.checkStatus(r.api.call(slotRunOptionsSetTerminate, r.ptr))
}

func (r *RunOptions) UnsetTerminate() error {
	return r.api.checkStatus(r.api.call(slotRunOptionsUnsetTerminate, r.ptr))
}

func (r *RunOptions) Close() {
	if r != nil && r.ptr != 0 {
		r.api.call(slotReleaseRunOptions, r.ptr)
		r.ptr = 0
	}
}

type Value struct {
	api   *API
	ptr   uintptr
	owner any // keeps Go backing slice alive for input tensors
}

func (a *API) NewFloat32Tensor(mem *MemoryInfo, data []float32, shape []int64) (*Value, error) {
	var dataPtr uintptr
	if len(data) > 0 {
		dataPtr = uintptr(unsafe.Pointer(&data[0]))
	}
	var shapePtr uintptr
	if len(shape) > 0 {
		shapePtr = uintptr(unsafe.Pointer(&shape[0]))
	}
	var valPtr uintptr
	st := a.call(
		slotCreateTensorWithDataAsOrtValue,
		mem.ptr,
		dataPtr,
		uintptr(len(data)*4),
		shapePtr,
		uintptr(len(shape)),
		uintptr(TensorElementTypeFloat),
		uintptr(unsafe.Pointer(&valPtr)),
	)
	runtime.KeepAlive(shape)
	if err := a.checkStatus(st); err != nil {
		return nil, err
	}
	return &Value{api: a, ptr: valPtr, owner: data}, nil
}

func (a *API) NewInt64Tensor(mem *MemoryInfo, data []int64, shape []int64) (*Value, error) {
	var dataPtr uintptr
	if len(data) > 0 {
		dataPtr = uintptr(unsafe.Pointer(&data[0]))
	}
	var shapePtr uintptr
	if len(shape) > 0 {
		shapePtr = uintptr(unsafe.Pointer(&shape[0]))
	}
	var valPtr uintptr
	st := a.call(
		slotCreateTensorWithDataAsOrtValue,
		mem.ptr,
		dataPtr,
		uintptr(len(data)*8),
		shapePtr,
		uintptr(len(shape)),
		uintptr(TensorElementTypeInt64),
		uintptr(unsafe.Pointer(&valPtr)),
	)
	runtime.KeepAlive(shape)
	if err := a.checkStatus(st); err != nil {
		return nil, err
	}
	return &Value{api: a, ptr: valPtr, owner: data}, nil
}

func (v *Value) Shape() ([]int64, int, error) {
	var info uintptr
	if err := v.api.checkStatus(v.api.call(slotGetTensorTypeAndShape, v.ptr, uintptr(unsafe.Pointer(&info)))); err != nil {
		return nil, 0, err
	}
	defer v.api.call(slotReleaseTensorTypeAndShapeInfo, info)

	var elemType int32
	if err := v.api.checkStatus(v.api.call(slotGetTensorElementType, info, uintptr(unsafe.Pointer(&elemType)))); err != nil {
		return nil, 0, err
	}
	var ndim uintptr
	if err := v.api.checkStatus(v.api.call(slotGetDimensionsCount, info, uintptr(unsafe.Pointer(&ndim)))); err != nil {
		return nil, 0, err
	}
	dims := make([]int64, ndim)
	if ndim > 0 {
		if err := v.api.checkStatus(v.api.call(slotGetDimensions, info, uintptr(unsafe.Pointer(&dims[0])), ndim)); err != nil {
			return nil, 0, err
		}
	}
	return dims, int(elemType), nil
}

func (v *Value) Float32Data() ([]float32, []int64, error) {
	dims, elemType, err := v.Shape()
	if err != nil {
		return nil, nil, err
	}
	if elemType != TensorElementTypeFloat {
		return nil, nil, fmt.Errorf("expected float32 tensor, got type %d", elemType)
	}
	n := int64(1)
	for _, d := range dims {
		n *= d
	}
	var dataPtr uintptr
	if err := v.api.checkStatus(v.api.call(slotGetTensorMutableData, v.ptr, uintptr(unsafe.Pointer(&dataPtr)))); err != nil {
		return nil, nil, err
	}
	out := make([]float32, n)
	if n > 0 {
		src := unsafe.Slice((*float32)(unsafe.Pointer(dataPtr)), n)
		copy(out, src)
	}
	return out, dims, nil
}

func (v *Value) Close() {
	if v != nil && v.ptr != 0 {
		v.api.call(slotReleaseValue, v.ptr)
		v.ptr = 0
		v.owner = nil
	}
}

type Session struct {
	api *API
	ptr uintptr
}

func (a *API) CreateSession(env *Env, modelPath string, opts *SessionOptions) (*Session, error) {
	wPath, err := syscall.UTF16PtrFromString(modelPath)
	if err != nil {
		return nil, err
	}
	var ptr uintptr
	st := a.call(slotCreateSession, env.ptr, uintptr(unsafe.Pointer(wPath)), opts.ptr, uintptr(unsafe.Pointer(&ptr)))
	runtime.KeepAlive(wPath)
	if err := a.checkStatus(st); err != nil {
		return nil, err
	}
	return &Session{api: a, ptr: ptr}, nil
}

func (s *Session) Run(runOpts *RunOptions, inputNames []string, inputs []*Value, outputNames []string) ([]*Value, error) {
	cInNames, inNamePtrs := cstrSlice(inputNames)
	cOutNames, outNamePtrs := cstrSlice(outputNames)
	inPtrs := make([]uintptr, len(inputs))
	for i, v := range inputs {
		inPtrs[i] = v.ptr
	}
	outPtrs := make([]uintptr, len(outputNames))
	var roPtr uintptr
	if runOpts != nil {
		roPtr = runOpts.ptr
	}
	st := s.api.call(
		slotRun,
		s.ptr,
		roPtr,
		uintptr(unsafe.Pointer(&inNamePtrs[0])),
		uintptr(unsafe.Pointer(&inPtrs[0])),
		uintptr(len(inputs)),
		uintptr(unsafe.Pointer(&outNamePtrs[0])),
		uintptr(len(outputNames)),
		uintptr(unsafe.Pointer(&outPtrs[0])),
	)
	runtime.KeepAlive(cInNames)
	runtime.KeepAlive(cOutNames)
	runtime.KeepAlive(inNamePtrs)
	runtime.KeepAlive(outNamePtrs)
	runtime.KeepAlive(inPtrs)
	runtime.KeepAlive(inputs)
	if err := s.api.checkStatus(st); err != nil {
		return nil, err
	}
	outs := make([]*Value, len(outPtrs))
	for i, p := range outPtrs {
		outs[i] = &Value{api: s.api, ptr: p}
	}
	return outs, nil
}

func (s *Session) Close() {
	if s != nil && s.ptr != 0 {
		s.api.call(slotReleaseSession, s.ptr)
		s.ptr = 0
	}
}

type IoBinding struct {
	api *API
	ptr uintptr
}

func (s *Session) CreateIoBinding() (*IoBinding, error) {
	var ptr uintptr
	st := s.api.call(slotCreateIoBinding, s.ptr, uintptr(unsafe.Pointer(&ptr)))
	if err := s.api.checkStatus(st); err != nil {
		return nil, err
	}
	return &IoBinding{api: s.api, ptr: ptr}, nil
}

func (b *IoBinding) BindInput(name string, val *Value) error {
	cName := append([]byte(name), 0)
	st := b.api.call(slotBindInput, b.ptr, uintptr(unsafe.Pointer(&cName[0])), val.ptr)
	runtime.KeepAlive(cName)
	runtime.KeepAlive(val)
	return b.api.checkStatus(st)
}

func (b *IoBinding) BindOutputToDevice(name string, mem *MemoryInfo) error {
	cName := append([]byte(name), 0)
	st := b.api.call(slotBindOutputToDevice, b.ptr, uintptr(unsafe.Pointer(&cName[0])), mem.ptr)
	runtime.KeepAlive(cName)
	runtime.KeepAlive(mem)
	return b.api.checkStatus(st)
}

func (b *IoBinding) ClearBoundInputs() {
	if b != nil && b.ptr != 0 {
		b.api.call(slotClearBoundInputs, b.ptr)
	}
}

func (b *IoBinding) ClearBoundOutputs() {
	if b != nil && b.ptr != 0 {
		b.api.call(slotClearBoundOutputs, b.ptr)
	}
}

func (b *IoBinding) SynchronizeOutputs() error {
	return b.api.checkStatus(b.api.call(slotSynchronizeBoundOutputs, b.ptr))
}

func (b *IoBinding) GetBoundOutputValues() ([]*Value, error) {
	var allocPtr uintptr
	if err := b.api.checkStatus(b.api.call(slotGetAllocatorWithDefaultOptions, uintptr(unsafe.Pointer(&allocPtr)))); err != nil {
		return nil, err
	}
	var outArrPtr uintptr
	var count uintptr
	st := b.api.call(slotGetBoundOutputValues, b.ptr, allocPtr, uintptr(unsafe.Pointer(&outArrPtr)), uintptr(unsafe.Pointer(&count)))
	if err := b.api.checkStatus(st); err != nil {
		return nil, err
	}
	defer func() {
		if outArrPtr != 0 {
			_ = b.api.checkStatus(b.api.call(slotAllocatorFree, allocPtr, outArrPtr))
		}
	}()
	n := int(count)
	outs := make([]*Value, n)
	if n > 0 && outArrPtr != 0 {
		ptrs := unsafe.Slice((*uintptr)(unsafe.Pointer(outArrPtr)), n)
		for i := 0; i < n; i++ {
			outs[i] = &Value{api: b.api, ptr: ptrs[i]}
		}
	}
	return outs, nil
}

func (b *IoBinding) Close() {
	if b != nil && b.ptr != 0 {
		b.api.call(slotReleaseIoBinding, b.ptr)
		b.ptr = 0
	}
}

func (s *Session) RunWithBinding(runOpts *RunOptions, binding *IoBinding) error {
	var roPtr uintptr
	if runOpts != nil {
		roPtr = runOpts.ptr
	}
	st := s.api.call(slotRunWithBinding, s.ptr, roPtr, binding.ptr)
	runtime.KeepAlive(binding)
	return s.api.checkStatus(st)
}

func cstrSlice(ss []string) ([][]byte, []uintptr) {
	bufs := make([][]byte, len(ss))
	ptrs := make([]uintptr, len(ss))
	for i, s := range ss {
		b := append([]byte(s), 0)
		bufs[i] = b
		ptrs[i] = uintptr(unsafe.Pointer(&b[0]))
	}
	return bufs, ptrs
}

func cstrToGo(p uintptr) string {
	if p == 0 {
		return ""
	}
	var b []byte
	for i := uintptr(0); i < 4096; i++ {
		c := *(*byte)(unsafe.Pointer(p + i))
		if c == 0 {
			break
		}
		b = append(b, c)
	}
	return string(b)
}
