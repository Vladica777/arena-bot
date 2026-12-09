/*
 * Arena Bot.app main executable.
 *
 * Embeds the CPython runtime bundled in the app (libpython in Contents/Frameworks,
 * the standard library in Contents/Resources/python) and runs
 * Contents/Resources/app/arena_bot_main.py in this same process. Keeping Python
 * in-process (instead of spawning a separate interpreter) means macOS sees one
 * app: the Dock shows "Arena Bot" with its icon, and the Screen Recording and
 * Accessibility permissions are granted to this bundle's identifier and signature.
 *
 * The interpreter runs isolated: PYTHON* environment variables and the user
 * site-packages directory are ignored, so a developer Python setup cannot leak in.
 */
#include <Python.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int finish(PyStatus status, PyConfig *config)
{
    PyConfig_Clear(config);
    if (PyStatus_IsExit(status)) {
        return status.exitcode;
    }
    Py_ExitStatusException(status);   /* prints the error and exits */
    return 1;
}

static int dirname_inplace(char *path)
{
    char *slash = strrchr(path, '/');
    if (slash == NULL || slash == path) {
        return -1;
    }
    *slash = '\0';
    return 0;
}

#define CHECK(expr) do { status = (expr); if (PyStatus_Exception(status)) return finish(status, &config); } while (0)

int main(int argc, char **argv)
{
    char raw[PATH_MAX];
    uint32_t size = sizeof(raw);
    char exe[PATH_MAX];
    char contents[PATH_MAX];
    char home[PATH_MAX], stdlib[PATH_MAX], dynload[PATH_MAX];
    char app[PATH_MAX], site[PATH_MAX], entry[PATH_MAX];
    wchar_t *wide;
    PyStatus status;
    PyConfig config;

    if (_NSGetExecutablePath(raw, &size) != 0 || realpath(raw, exe) == NULL) {
        fprintf(stderr, "Arena Bot: cannot resolve the executable path\n");
        return 70;
    }
    /* exe = <bundle>/Contents/MacOS/ArenaBot -> contents = <bundle>/Contents */
    strlcpy(contents, exe, sizeof(contents));
    if (dirname_inplace(contents) != 0 || dirname_inplace(contents) != 0) {
        fprintf(stderr, "Arena Bot: unexpected executable location: %s\n", exe);
        return 70;
    }
    snprintf(home, sizeof(home), "%s/Resources/python", contents);
    snprintf(stdlib, sizeof(stdlib), "%s/lib/python%d.%d", home, PY_MAJOR_VERSION, PY_MINOR_VERSION);
    snprintf(dynload, sizeof(dynload), "%s/lib-dynload", stdlib);
    snprintf(app, sizeof(app), "%s/Resources/app", contents);
    snprintf(site, sizeof(site), "%s/Resources/site-packages", contents);
    snprintf(entry, sizeof(entry), "%s/arena_bot_main.py", app);

    PyConfig_InitIsolatedConfig(&config);
    config.write_bytecode = 0;          /* never write into the signed bundle */
    config.user_site_directory = 0;
    config.install_signal_handlers = 1;

    CHECK(PyConfig_SetBytesString(&config, &config.home, home));
    CHECK(PyConfig_SetBytesString(&config, &config.program_name, exe));
    CHECK(PyConfig_SetBytesString(&config, &config.run_filename, entry));
    CHECK(PyConfig_SetBytesArgv(&config, argc, argv));

    config.module_search_paths_set = 1;
    const char *paths[] = { app, stdlib, dynload, site };
    for (size_t i = 0; i < sizeof(paths) / sizeof(paths[0]); i++) {
        wide = Py_DecodeLocale(paths[i], NULL);
        if (wide == NULL) {
            fprintf(stderr, "Arena Bot: cannot decode path %s\n", paths[i]);
            PyConfig_Clear(&config);
            return 70;
        }
        status = PyWideStringList_Append(&config.module_search_paths, wide);
        PyMem_RawFree(wide);
        if (PyStatus_Exception(status)) {
            return finish(status, &config);
        }
    }

    CHECK(Py_InitializeFromConfig(&config));
    PyConfig_Clear(&config);
    return Py_RunMain();
}
