/* Predictor2026.exe: starts the standalone program with the bundled validated runtime, without a console window. */
#include <windows.h>
#include <wchar.h>
int WINAPI wWinMain(HINSTANCE h, HINSTANCE p, PWSTR cmd, int show) {
    wchar_t dir[MAX_PATH], exe[MAX_PATH], script[MAX_PATH], line[3 * MAX_PATH];
    DWORD n = GetModuleFileNameW(NULL, dir, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return 1;
    wchar_t *s = wcsrchr(dir, L'\\'); if (s) *s = 0;
    swprintf(exe, MAX_PATH, L"%ls\\py313\\pythonw.exe", dir);
    swprintf(script, MAX_PATH, L"%ls\\start.py", dir);
    if (GetFileAttributesW(exe) == INVALID_FILE_ATTRIBUTES || GetFileAttributesW(script) == INVALID_FILE_ATTRIBUTES) {
        MessageBoxW(NULL, L"The program folder is incomplete (py313\\pythonw.exe or start.py is missing).\n"
                          L"Unpack the whole Predictor2026 zip file again and start Predictor2026.exe from the unpacked folder.",
                    L"Predictor2026", MB_ICONERROR);
        return 1;
    }
    if (wcslen(dir) > 120) {
        MessageBoxW(NULL, L"The program folder path is too long for Windows (some files of the Python runtime may be missing or fail to load).\n"
                          L"Move or unpack the Predictor2026 folder to a short path, for example C:\\Predictor2026 or Documents\\Predictor2026.",
                    L"Predictor2026", MB_ICONWARNING);
    }
    swprintf(line, 3 * MAX_PATH, L"\"%ls\" -I \"%ls\"", exe, script);
    STARTUPINFOW si; PROCESS_INFORMATION pi; ZeroMemory(&si, sizeof si); si.cb = sizeof si; ZeroMemory(&pi, sizeof pi);
    if (!CreateProcessW(exe, line, NULL, NULL, FALSE, 0, NULL, dir, &si, &pi)) {
        MessageBoxW(NULL, L"Predictor2026 could not start the bundled Python runtime.", L"Predictor2026", MB_ICONERROR);
        return 1;
    }
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
    return 0;
}
