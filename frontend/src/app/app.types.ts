export enum AppPaths {
    Login = 'login',
    SsoCallback = 'auth/microsoft/callback',
    EmptyState = 'empty-state/:type',
    /**
     * Post-login landing route. Absolute, so it is passed to router.navigate
     * rather than used as a route `path`.
     */
    Workspace = '/app/workspace',
    /** Landing route for runtime (workflow) apps. */
    RunHistory = '/app/runs'
}
